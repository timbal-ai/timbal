"""Tests for platform tool proxy client and Tool credential fallback."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pydantic import SecretStr
from timbal.core.agent import Agent
from timbal.core.test_model import TestModel
from timbal.core.tool import Tool
from timbal.core.workflow import Workflow
from timbal.errors import CredentialNotAvailable, PlatformError, ToolProxyUnavailable
from timbal.platform.tool_proxy import build_tool_proxy_headers, execute_tool_proxy
from timbal.state import RunContext, get_run_context, set_call_id, set_run_context
from timbal.state.config import PlatformAuth, PlatformAuthType, PlatformConfig, PlatformSubject
from timbal.state.config_loader import FileConfig
from timbal.tools import FirecrawlSearch, WebSearch
from timbal.types.content import ToolUseContent
from timbal.types.message import Message


def _platform_config() -> PlatformConfig:
    return PlatformConfig(
        host="api.example.com",
        auth=PlatformAuth(type=PlatformAuthType.BEARER, token=SecretStr("platform-key")),
        subject=PlatformSubject(org_id="org-1", app_id="app-9", project_id="proj-7", rev="main"),
    )


def _empty_file_config(*_args, **_kwargs) -> FileConfig:
    return FileConfig(None, None, None, None)


@pytest.fixture(autouse=True)
def _isolated_context(monkeypatch):
    monkeypatch.setattr(
        "timbal.state.config_loader.load_file_config",
        _empty_file_config,
    )
    monkeypatch.setattr("timbal.state.config_loader._cached_default_config", None)
    monkeypatch.setattr("timbal.state.config_loader._default_config_resolved", False)
    for var in (
        "TIMBAL_APP_ID",
        "TIMBAL_PROJECT_ID",
        "TIMBAL_REV",
        "TIMBAL_API_KEY",
        "TIMBAL_API_HOST",
        "TIMBAL_ORG_ID",
        "FIRECRAWL_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    set_run_context(None)  # type: ignore[arg-type]
    set_call_id(None)


def test_build_tool_proxy_headers_from_subject():
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)
    set_call_id("call-abc")

    headers = build_tool_proxy_headers()

    assert headers["x-timbal-run-id"] == run_context.id
    assert headers["x-timbal-call-id"] == "call-abc"
    assert headers["x-timbal-app-id"] == "app-9"
    assert headers["x-timbal-project-id"] == "proj-7"
    assert headers["x-timbal-rev"] == "main"
    assert "x-timbal-version" in headers


def test_build_tool_proxy_headers_env_fallback(monkeypatch):
    run_context = RunContext(
        platform_config=PlatformConfig(
            host="api.example.com",
            auth=PlatformAuth(type=PlatformAuthType.BEARER, token=SecretStr("k")),
            subject=PlatformSubject(org_id="org-1"),
        ),
        tracing_provider=None,
    )
    set_run_context(run_context)
    monkeypatch.setenv("TIMBAL_APP_ID", "env-app")
    monkeypatch.setenv("TIMBAL_PROJECT_ID", "env-project")

    headers = build_tool_proxy_headers()
    assert headers["x-timbal-app-id"] == "env-app"
    assert headers["x-timbal-project-id"] == "env-project"
    assert "x-timbal-call-id" not in headers


@pytest.mark.asyncio
async def test_execute_tool_proxy_posts_to_tools_path():
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)
    set_call_id("call-1")

    mock_response = MagicMock()
    mock_response.json.return_value = {"markdown": "hello"}

    with patch("timbal.platform.tool_proxy._request", new_callable=AsyncMock) as mock_request:
        mock_request.return_value = mock_response
        result = await execute_tool_proxy(
            "firecrawl_scrape",
            {"url": "https://example.com", "formats": ["markdown"]},
        )

    assert result == {"markdown": "hello"}
    mock_request.assert_awaited_once()
    args, kwargs = mock_request.await_args
    assert args[0] == "POST"
    assert args[1] == "orgs/org-1/proxies/v1/tools/firecrawl_scrape"
    assert kwargs["json"] == {"url": "https://example.com", "formats": ["markdown"]}
    assert kwargs["headers"]["x-timbal-app-id"] == "app-9"
    assert kwargs["headers"]["x-timbal-project-id"] == "proj-7"
    assert kwargs["headers"]["x-timbal-run-id"] == run_context.id
    assert kwargs["headers"]["x-timbal-call-id"] == "call-1"
    assert "x-timbal-integration-id" not in kwargs["headers"]


@pytest.mark.asyncio
async def test_execute_tool_proxy_scopes_request_to_integration():
    set_run_context(RunContext(platform_config=_platform_config(), tracing_provider=None))
    with patch("timbal.platform.tool_proxy._request", new_callable=AsyncMock) as request:
        request.return_value = httpx.Response(200, json={"output": {"rows": []}})
        await execute_tool_proxy("sap_odata_read", {"operation": "orders"}, integration_id="123")
    assert request.await_args.kwargs["headers"]["x-timbal-integration-id"] == "123"
    assert request.await_args.kwargs["json"] == {"operation": "orders"}
    assert "max_retries" not in request.await_args.kwargs


@pytest.mark.asyncio
async def test_sap_status_request_disables_transport_replay():
    set_run_context(RunContext(platform_config=_platform_config(), tracing_provider=None))
    with patch("timbal.platform.tool_proxy._request", new_callable=AsyncMock) as request:
        request.return_value = httpx.Response(200, json={"output": {"state": "pending"}})
        await execute_tool_proxy("sap_odata_status_update", {"operation": "update"}, integration_id="123")
    assert request.await_args.kwargs["max_retries"] == 0


@pytest.mark.asyncio
async def test_execute_tool_proxy_resolves_platform_config_from_env(monkeypatch):
    monkeypatch.setenv("TIMBAL_API_KEY", "sk-platform")
    monkeypatch.setenv("TIMBAL_ORG_ID", "org-from-env")
    monkeypatch.setenv("TIMBAL_API_HOST", "api.env.test")

    run_context = RunContext(tracing_provider=None)
    set_run_context(run_context)
    assert run_context.platform_config is not None
    assert run_context.platform_config.host == "api.env.test"
    assert run_context.platform_config.subject is not None
    assert run_context.platform_config.subject.org_id == "org-from-env"

    mock_response = MagicMock()
    mock_response.json.return_value = {"ok": True}

    with patch("timbal.platform.tool_proxy._request", new_callable=AsyncMock) as mock_request:
        mock_request.return_value = mock_response
        result = await execute_tool_proxy("tavily_search", {"query": "hello"})

    assert result == {"ok": True}
    ctx = get_run_context()
    assert ctx is not None
    assert ctx.platform_config is not None
    assert ctx.platform_config.host == "api.env.test"
    assert ctx.platform_config.subject is not None
    assert ctx.platform_config.subject.org_id == "org-from-env"

    args, _ = mock_request.await_args
    assert args[1] == "orgs/org-from-env/proxies/v1/tools/tavily_search"


@pytest.mark.asyncio
async def test_execute_tool_proxy_requires_platform_auth(monkeypatch):
    monkeypatch.delenv("TIMBAL_API_KEY", raising=False)
    monkeypatch.delenv("TIMBAL_ORG_ID", raising=False)

    run_context = RunContext(tracing_provider=None)
    set_run_context(run_context)

    with pytest.raises(ToolProxyUnavailable, match="Tool proxy requires platform_config"):
        await execute_tool_proxy("firecrawl_scrape", {"url": "https://example.com"})


@pytest.mark.asyncio
async def test_execute_tool_proxy_raises_platform_error_on_http_failure():
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    request = httpx.Request("POST", "https://api.example.com/orgs/org-1/proxies/v1/tools/t")
    httpx.Response(404, request=request, text="not found")

    with patch(
        "timbal.platform.tool_proxy._request",
        new_callable=AsyncMock,
        side_effect=PlatformError("proxy failed"),
    ):
        with pytest.raises(PlatformError, match="proxy failed"):
            await execute_tool_proxy("firecrawl_scrape", {"url": "https://example.com"})


@pytest.mark.asyncio
async def test_tool_falls_back_to_proxy_on_credential_not_available():
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    async def _handler(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    tool = Tool(name="firecrawl_scrape", handler=_handler, tracing_provider=None)

    with patch(
        "timbal.core.tool.execute_tool_proxy",
        new_callable=AsyncMock,
        return_value={"proxied": True},
    ) as mock_proxy:
        result = await tool(url="https://example.com").collect()

    mock_proxy.assert_awaited_once_with("firecrawl_scrape", {"url": "https://example.com"})
    assert result.status.code == "success"
    assert result.output == {"proxied": True}


@pytest.mark.asyncio
async def test_tool_proxy_failure_surfaces_as_tool_error():
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    async def _handler(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    tool = Tool(name="firecrawl_scrape", handler=_handler, tracing_provider=None)

    with patch(
        "timbal.core.tool.execute_tool_proxy",
        new_callable=AsyncMock,
        side_effect=PlatformError("upstream proxy error"),
    ):
        result = await tool(url="https://example.com").collect()

    assert result.status.code == "error"
    assert result.error is not None
    assert result.error["type"] == "PlatformError"
    assert "upstream proxy error" in result.error["message"]


@pytest.mark.asyncio
async def test_tool_proxy_refreshes_stale_cached_none_config(monkeypatch):
    """A default platform-config resolution that cached None earlier must not block
    the proxy when TIMBAL_API_KEY / TIMBAL_ORG_ID are set later in the process."""
    import timbal.state.config_loader as config_loader

    # Poison the default-config cache with None (simulates an earlier resolution
    # before env credentials were set).
    monkeypatch.setattr(config_loader, "_cached_default_config", None)
    monkeypatch.setattr(config_loader, "_default_config_resolved", True)

    monkeypatch.setenv("TIMBAL_API_KEY", "sk-platform")
    monkeypatch.setenv("TIMBAL_API_HOST", "api.example.com")
    monkeypatch.setenv("TIMBAL_ORG_ID", "org-123")

    run_context = RunContext(tracing_provider=None)
    set_run_context(run_context)
    assert run_context.platform_config is None

    async def _handler(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    tool = Tool(name="firecrawl_scrape", handler=_handler, tracing_provider=None)

    mock_response = MagicMock()
    mock_response.json.return_value = {"proxied": True}

    with patch("timbal.platform.tool_proxy._request", new_callable=AsyncMock) as mock_request:
        mock_request.return_value = mock_response
        result = await tool(url="https://example.com").collect()

    assert result.status.code == "success"
    assert result.output == {"proxied": True}
    args, _ = mock_request.await_args
    assert args[1] == "orgs/org-123/proxies/v1/tools/firecrawl_scrape"


@pytest.mark.asyncio
async def test_tool_missing_org_id_surfaces_tool_proxy_unavailable(monkeypatch):
    """Platform auth without org subject must not mask ToolProxyUnavailable as a
    provider credential error."""
    monkeypatch.setenv("TIMBAL_API_KEY", "sk-platform")
    monkeypatch.setenv("TIMBAL_API_HOST", "api.example.com")
    monkeypatch.delenv("TIMBAL_ORG_ID", raising=False)

    run_context = RunContext(tracing_provider=None)
    set_run_context(run_context)

    async def _handler(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    tool = Tool(name="firecrawl_scrape", handler=_handler, tracing_provider=None)
    result = await tool(url="https://example.com").collect()

    assert result.status.code == "error"
    assert result.error is not None
    assert result.error["type"] == "ToolProxyUnavailable"
    assert "TIMBAL_ORG_ID" in result.error["message"]
    assert "Firecrawl credentials not found" not in result.error["message"]


@pytest.mark.parametrize("status_code", [403, 404, 501])
@pytest.mark.asyncio
async def test_tool_proxy_not_implemented_reraises_credential_error(status_code):
    """When the platform has no proxy for this tool (403, or 404/501 fallbacks),
    surface the actionable CredentialNotAvailable (set local creds) instead of
    the opaque platform error."""
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    async def _handler(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    tool = Tool(name="firecrawl_scrape", handler=_handler, tracing_provider=None)

    with patch(
        "timbal.core.tool.execute_tool_proxy",
        new_callable=AsyncMock,
        side_effect=PlatformError("not found", status_code=status_code),
    ):
        result = await tool(url="https://example.com").collect()

    assert result.status.code == "error"
    assert result.error is not None
    assert result.error["type"] == "CredentialNotAvailable"
    assert "Firecrawl credentials not found" in result.error["message"]


@pytest.mark.asyncio
async def test_tool_proxy_other_4xx_surfaces_platform_error():
    """A real proxy failure (e.g. 400 bad request) must surface as PlatformError,
    not be masked by the credential error."""
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    async def _handler(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    tool = Tool(name="firecrawl_scrape", handler=_handler, tracing_provider=None)

    with patch(
        "timbal.core.tool.execute_tool_proxy",
        new_callable=AsyncMock,
        side_effect=PlatformError("bad request", status_code=400),
    ):
        result = await tool(url="https://example.com").collect()

    assert result.status.code == "error"
    assert result.error is not None
    assert result.error["type"] == "PlatformError"
    assert "bad request" in result.error["message"]


@pytest.mark.asyncio
async def test_tool_proxy_failure_traceback_not_chained_to_credential_error():
    """A proxy failure unrelated to credentials must not carry the earlier
    CredentialNotAvailable as implicit exception context — it makes the trace
    traceback read as an auth problem when the real error is downstream."""
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    async def _handler(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    tool = Tool(name="firecrawl_scrape", handler=_handler, tracing_provider=None)

    with patch(
        "timbal.core.tool.execute_tool_proxy",
        new_callable=AsyncMock,
        side_effect=PlatformError("bad request", status_code=400),
    ):
        result = await tool(url="https://example.com").collect()

    assert result.status.code == "error"
    assert result.error is not None
    assert result.error["type"] == "PlatformError"
    assert "CredentialNotAvailable" not in result.error["traceback"]
    assert "credentials not found" not in result.error["traceback"]


@pytest.mark.asyncio
async def test_tool_proxy_failure_exception_context_is_clean():
    """Direct check on the raised exception: __context__ must not be the
    credential error that triggered the proxy fallback."""
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    from timbal.errors import CredentialNotAvailable

    async def _handler(url: str) -> dict:  # noqa: ARG001
        raise CredentialNotAvailable("Firecrawl", env_vars=["FIRECRAWL_API_KEY"])

    tool = Tool(name="firecrawl_scrape", handler=_handler, tracing_provider=None)
    validated_input = {"url": "https://example.com"}

    with patch(
        "timbal.core.tool.execute_tool_proxy",
        new_callable=AsyncMock,
        side_effect=PlatformError("bad request", status_code=400),
    ):
        with pytest.raises(PlatformError) as exc_info:
            async for _ in tool._execute_handler(validated_input, run_context, None):
                pass

    chain = []
    exc = exc_info.value
    while exc is not None:
        chain.append(type(exc).__name__)
        exc = exc.__context__
    assert "CredentialNotAvailable" not in chain


@pytest.mark.asyncio
async def test_tool_collect_passes_run_call_id_in_proxy_headers():
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    async def _handler(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    tool = Tool(name="firecrawl_scrape", handler=_handler, tracing_provider=None)

    mock_response = MagicMock()
    mock_response.json.return_value = {"proxied": True}

    with patch("timbal.platform.tool_proxy._request", new_callable=AsyncMock) as mock_request:
        mock_request.return_value = mock_response
        result = await tool(url="https://example.com").collect()

    assert result.status.code == "success"
    _, kwargs = mock_request.await_args
    headers = kwargs["headers"]
    assert headers["x-timbal-run-id"] == run_context.id
    assert headers["x-timbal-call-id"]  # set by Tool.__call__ before handler runs


@pytest.mark.asyncio
async def test_firecrawl_scrape_uses_proxy_without_local_credentials(monkeypatch):
    monkeypatch.setenv("TIMBAL_API_KEY", "sk-platform")
    monkeypatch.setenv("TIMBAL_ORG_ID", "org-fc")
    monkeypatch.setenv("TIMBAL_API_HOST", "api.example.com")

    from timbal.tools.firecrawl import FirecrawlScrape

    run_context = RunContext(tracing_provider=None)
    set_run_context(run_context)

    mock_response = MagicMock()
    mock_response.json.return_value = {"data": {"markdown": "# Example"}}

    with patch("timbal.platform.tool_proxy._request", new_callable=AsyncMock) as mock_request:
        mock_request.return_value = mock_response
        tool = FirecrawlScrape(tracing_provider=None)
        result = await tool(url="https://example.com", formats=["markdown"]).collect()

    assert result.status.code == "success"
    assert result.output == {"data": {"markdown": "# Example"}}
    args, kwargs = mock_request.await_args
    assert args[1] == "orgs/org-fc/proxies/v1/tools/firecrawl_scrape"
    assert kwargs["json"]["url"] == "https://example.com"
    assert kwargs["json"]["formats"] == ["markdown"]


@pytest.mark.asyncio
async def test_workflow_plain_step_unaffected_by_proxy():
    """A normal function step (no credentials) never touches the proxy."""
    run_context = RunContext(tracing_provider=None)
    set_run_context(run_context)

    def add(x: int, y: int) -> int:
        return x + y

    workflow = Workflow(name="math", tracing_provider=None).step(add)

    with patch("timbal.core.tool.execute_tool_proxy", new_callable=AsyncMock) as mock_proxy:
        result = await workflow(x=2, y=3).collect()

    mock_proxy.assert_not_awaited()
    assert result.status.code == "success"
    assert result.output == 5


@pytest.mark.asyncio
async def test_workflow_credential_step_proxies_when_configured():
    """A credential tool step with no local creds proxies through the platform."""
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    async def firecrawl_scrape(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    workflow = Workflow(name="scraper", tracing_provider=None).step(firecrawl_scrape)

    with patch(
        "timbal.core.tool.execute_tool_proxy",
        new_callable=AsyncMock,
        return_value={"proxied": True},
    ) as mock_proxy:
        result = await workflow(url="https://example.com").collect()

    mock_proxy.assert_awaited_once_with("firecrawl_scrape", {"url": "https://example.com"})
    assert result.status.code == "success"
    assert result.output == {"proxied": True}


@pytest.mark.asyncio
async def test_workflow_credential_step_no_platform_config_surfaces_credential_error(monkeypatch):
    """Running locally (no platform config), a credential step must surface the
    actionable CredentialNotAvailable, not an opaque proxy error."""
    monkeypatch.delenv("TIMBAL_API_KEY", raising=False)
    monkeypatch.delenv("TIMBAL_ORG_ID", raising=False)

    run_context = RunContext(tracing_provider=None)
    set_run_context(run_context)
    assert run_context.platform_config is None

    async def firecrawl_scrape(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    workflow = Workflow(name="scraper", tracing_provider=None).step(firecrawl_scrape)

    result = await workflow(url="https://example.com").collect()

    assert result.status.code == "error"
    # The workflow surfaces the step's credential error, not a proxy/config error.
    assert "Firecrawl credentials not found" in str(result.error)


@pytest.mark.asyncio
async def test_agent_tool_call_proxies_when_configured():
    """An agent tool with no local creds is proxied through the platform when the
    LLM calls it."""
    run_context = RunContext(platform_config=_platform_config(), tracing_provider=None)
    set_run_context(run_context)

    async def firecrawl_scrape(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    agent = Agent(
        name="scraper_agent",
        model=TestModel(responses=[
            Message(
                role="assistant",
                content=[ToolUseContent(id="c1", name="firecrawl_scrape", input={"url": "https://example.com"})],
                stop_reason="tool_use",
            ),
            "Scraped successfully.",
        ]),
        tools=[firecrawl_scrape],
        tracing_provider=None,
    )

    with patch(
        "timbal.core.tool.execute_tool_proxy",
        new_callable=AsyncMock,
        return_value={"markdown": "# Example"},
    ) as mock_proxy:
        result = await agent(prompt="Scrape example.com").collect()

    mock_proxy.assert_awaited_once_with("firecrawl_scrape", {"url": "https://example.com"})
    assert result.status.code == "success"
    assert isinstance(result.output, Message)
    assert "Scraped successfully." in result.output.collect_text()


@pytest.mark.asyncio
async def test_agent_tool_call_no_platform_config_surfaces_credential_error(monkeypatch):
    """Running locally (no platform config), an agent tool with no creds surfaces
    the actionable credential error to the model instead of an opaque proxy error."""
    monkeypatch.delenv("TIMBAL_API_KEY", raising=False)
    monkeypatch.delenv("TIMBAL_ORG_ID", raising=False)

    run_context = RunContext(tracing_provider=None)
    set_run_context(run_context)
    assert run_context.platform_config is None

    async def firecrawl_scrape(url: str) -> dict:
        from timbal.tools._creds import resolve_api_key

        await resolve_api_key(
            provider_name="Firecrawl",
            env_var="FIRECRAWL_API_KEY",
            integration=None,
            api_key=None,
        )
        return {"url": url}

    agent = Agent(
        name="scraper_agent",
        model=TestModel(responses=[
            Message(
                role="assistant",
                content=[ToolUseContent(id="c1", name="firecrawl_scrape", input={"url": "https://example.com"})],
                stop_reason="tool_use",
            ),
            "I could not scrape the page.",
        ]),
        tools=[firecrawl_scrape],
        tracing_provider=None,
    )

    # Agent catches the tool error, feeds it back to the model, and keeps going.
    result = await agent(prompt="Scrape example.com").collect()

    assert result.status.code == "success"
    assert "I could not scrape the page." in result.output.collect_text()

    # The tool span must carry the actionable credential error (not a proxy/config error).
    tool_spans = [
        span
        for span in run_context._trace.values()
        if getattr(span, "path", "").endswith("firecrawl_scrape")
    ]
    assert tool_spans, "expected a firecrawl_scrape tool span in the trace"
    tool_error = tool_spans[0].error
    assert tool_error is not None
    assert tool_error["type"] == "CredentialNotAvailable"
    assert "Firecrawl credentials not found" in tool_error["message"]


# --- The tool's name on the platform ---


def _without_credentials() -> None:
    raise CredentialNotAvailable("Firecrawl", env_vars=["FIRECRAWL_API_KEY"])


class _SiteSearch(FirecrawlSearch):
    """A framework tool under a project's own class and name."""

    name: str = "site_search"


class _Lookup(Tool):
    """A project's own tool. Its declared name means nothing to the platform."""

    name: str = "firecrawl_search"

    def __init__(self, **kwargs) -> None:
        def _lookup(query: str) -> dict:  # noqa: ARG001
            _without_credentials()

        super().__init__(handler=_lookup, **kwargs)


class _StreamedSearch(FirecrawlSearch):
    def __init__(self, **kwargs) -> None:
        async def _search(query: str):
            _without_credentials()
            yield query

        Tool.__init__(self, handler=_search, **kwargs)


@pytest.mark.parametrize("name", [None, "firecrawl_search", "search"])
@pytest.mark.parametrize("tool_class", [FirecrawlSearch, _SiteSearch, _StreamedSearch])
async def test_framework_tool_is_proxied_under_its_own_name(tool_class, name):
    """Renaming a framework tool must not change what the platform is asked to run."""
    set_run_context(RunContext(platform_config=_platform_config(), tracing_provider=None))
    tool = tool_class(tracing_provider=None, **({"name": name} if name else {}))

    with patch("timbal.core.tool.execute_tool_proxy", AsyncMock(return_value={"proxied": True})) as mock_proxy:
        result = await tool(query="timbal").collect()

    assert result.output == {"proxied": True}
    mock_proxy.assert_awaited_once()
    assert mock_proxy.await_args.args[0] == "firecrawl_search"
    assert mock_proxy.await_args.args[1]["query"] == "timbal"
    # Traces and usage stay under the name the user gave it.
    assert result.path == tool.name
    assert result.usage == {f"{tool.name}:requests": 1}


async def test_renamed_workflow_step_is_proxied_under_the_tools_own_name():
    set_run_context(RunContext(platform_config=_platform_config(), tracing_provider=None))
    workflow = Workflow(name="digest", tracing_provider=None).step(FirecrawlSearch(name="search"), query="timbal")

    with patch("timbal.platform.tool_proxy._request", new_callable=AsyncMock) as mock_request:
        mock_request.return_value = MagicMock(json=MagicMock(return_value={"proxied": True}))
        result = await workflow().collect()

    assert result.output == {"proxied": True}
    assert mock_request.await_args.args[1] == "orgs/org-1/proxies/v1/tools/firecrawl_search"


async def test_renamed_framework_tool_uses_local_credentials_first(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-local")
    set_run_context(RunContext(platform_config=_platform_config(), tracing_provider=None))
    response = MagicMock(json=MagicMock(return_value={"local": True}))

    with (
        patch("httpx.AsyncClient.post", AsyncMock(return_value=response)) as mock_post,
        patch("timbal.core.tool.execute_tool_proxy", new_callable=AsyncMock) as mock_proxy,
    ):
        result = await FirecrawlSearch(name="search", tracing_provider=None)(query="timbal").collect()

    assert result.output == {"local": True}
    assert mock_post.await_args.kwargs["headers"]["Authorization"] == "Bearer fc-local"
    mock_proxy.assert_not_awaited()


@pytest.mark.parametrize(
    "tool",
    [
        Tool(name="lookup", handler=lambda query: _without_credentials(), tracing_provider=None),  # noqa: ARG005
        _Lookup(name="lookup", tracing_provider=None),
    ],
    ids=["tool", "subclass"],
)
async def test_custom_tool_is_only_proxied_under_the_name_it_was_given(tool):
    set_run_context(RunContext(platform_config=_platform_config(), tracing_provider=None))

    with patch(
        "timbal.core.tool.execute_tool_proxy", AsyncMock(side_effect=PlatformError("no proxy", status_code=403))
    ) as mock_proxy:
        result = await tool(query="timbal").collect()

    mock_proxy.assert_awaited_once_with("lookup", {"query": "timbal"})
    assert result.error["type"] == "CredentialNotAvailable"


@pytest.mark.parametrize("name", [None, "search"])
@pytest.mark.parametrize(
    ("provider", "env_var"),
    [
        ("tavily", "TAVILY_API_KEY"),
        ("scraperapi", "SCRAPERAPI_KEY"),
        ("cala", "CALA_API_KEY"),
        ("firecrawl", "FIRECRAWL_API_KEY"),
    ],
)
async def test_web_search_with_a_provider_still_asks_for_its_key(monkeypatch, provider, env_var, name):
    """``WebSearch(provider=...)`` makes up its name per provider. It runs on the caller's key:
    the platform has no such tool, so the missing key is what gets reported."""
    monkeypatch.delenv(env_var, raising=False)
    set_run_context(RunContext(platform_config=_platform_config(), tracing_provider=None))
    tool = WebSearch(provider=provider, tracing_provider=None, **({"name": name} if name else {}))
    assert tool.name == (name or f"{provider}_web_search")

    with patch(
        "timbal.core.tool.execute_tool_proxy", AsyncMock(side_effect=PlatformError("no proxy", status_code=403))
    ) as mock_proxy:
        result = await tool(query="timbal").collect()

    mock_proxy.assert_awaited_once()
    assert mock_proxy.await_args.args[0] == "web_search"
    assert result.error["type"] == "CredentialNotAvailable"
    assert env_var in result.error["message"]
