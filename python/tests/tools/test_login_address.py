"""A tool's login goes to its provider and nowhere else, whatever address the arguments name.

No network: requests stop at httpx's transport, so what is checked is what would have left, redirects included.
"""

from __future__ import annotations

import inspect
from importlib import import_module
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from timbal.core.tool import Tool
from timbal.platform.integrations import Integration
from timbal.tools._address import login_address, origin, provider_url, url_on

LOGIN = "made-up-login-0123456789"
ENV = {
    "salesforce": "SALESFORCE_SECURITY_TOKEN",
    "elasticsearch": "ELASTICSEARCH_API_KEY",
    "pinecone": "PINECONE_API_KEY",
    "slack": "SLACK_API_TOKEN",
    "covermanager": "COVERMANAGER_API_KEY",
    "higgsfield": "HF_KEY",
    "scraperapi": "SCRAPERAPI_KEY",
}


def tools_in(module: str, argument: str = "") -> list[type[Tool]]:
    """The module's tools, or those that take `argument`: one added later is covered too."""
    classes = [
        cls
        for name, cls in sorted(vars(import_module(f"timbal.tools.{module}")).items())
        if inspect.isclass(cls) and issubclass(cls, Tool) and cls.__module__.endswith(module) and name[0] != "_"
    ]
    return [cls for cls in classes if not argument or argument in cls().params_model.model_fields]


def taking(module: str, argument: str) -> Any:
    return pytest.mark.parametrize("cls", tools_in(module, argument), ids=lambda cls: cls.__name__)


def required_arguments(tool: Tool) -> dict[str, Any]:
    some = {"string": "x", "integer": 1, "number": 1, "boolean": True, "array": [], "object": {"a": "b"}}
    schema = tool.params_model.model_json_schema()
    return {name: some[schema["properties"][name].get("type", "string")] for name in schema.get("required", ())}


async def call(tool: Tool, **arguments: Any) -> Any:
    """Run the handler with `arguments`, and something in every other required one."""
    params = tool.params_model.model_validate({**required_arguments(tool), **arguments})
    return await tool.handler(**{name: getattr(params, name) for name in type(params).model_fields})


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    """Every request that would have left."""
    requests: list[httpx.Request] = []

    async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"request_id": "r1", "status": "completed"})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return requests


@pytest.fixture(autouse=True)
def _logins(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV.values():
        monkeypatch.setenv(name, LOGIN)
    for name in ("SALESFORCE_INSTANCE_URL", "ELASTICSEARCH_HOST"):
        monkeypatch.delenv(name, raising=False)


def connection(monkeypatch: pytest.MonkeyPatch, provider: str, **holds: str) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration(provider, "1")


def lookalikes(right: str) -> list[str]:
    """Addresses that are not `right` ("https://<host>") but read like it."""
    host = right.removeprefix("https://")
    domain = ".".join(host.split(".")[-2:])
    return [
        "https://evil.test",
        f"https://{host}.evil.test",
        f"https://{host}@evil.test",
        f"https://evil.test/{host}",
        f"https://evil.test?x=.{domain}",
        f"https://evil.test#.{domain}",
        f"https://evil.test\\.{domain}",
        f"https://evil.test%2f.{domain}",
        f"https://evil{domain}",
        f"http://{host}",
        f"https://{host}:8443",
        "https://xn--zzzzzz.test",  # a name that cannot be decoded
        "https://127.0.0.1",
        "https://[::1]",
        "https://",
    ]


async def refuses(tool: Tool, argument: str, addresses: list[str], sent: list[httpx.Request], **others: Any) -> None:
    for address in addresses:
        with pytest.raises(ValueError, match="Nothing was sent") as refused:
            await call(tool, **{argument: address}, **others)
        assert LOGIN not in str(refused.value)
        assert sent == [], address


def test_the_tools_that_take_an_address() -> None:
    """The enumeration below finds them all: an empty one would pass every test."""
    taken = {"salesforce": "instance_url", "elasticsearch": "host", "pinecone": "index_host", "higgsfield": "model"}
    assert {module: len(tools_in(module, argument)) for module, argument in taken.items()} == {
        "salesforce": 24,
        "elasticsearch": 11,
        "pinecone": 5,
        "higgsfield": 10,
    }


class TestSalesforce:
    ORG = "https://acme.my.salesforce.com"

    @taking("salesforce", "instance_url")
    async def test_only_a_salesforce_org(self, cls: type[Tool], sent: list[httpx.Request]) -> None:
        await refuses(cls(), "instance_url", lookalikes(self.ORG), sent)
        await call(cls(), instance_url=self.ORG)
        (request,) = sent
        assert str(request.url).startswith(f"{self.ORG}/services/data/")
        assert request.headers["authorization"] == f"Bearer {LOGIN}"

    @pytest.mark.parametrize("written", [f"{ORG}/", "https://ACME.my.salesforce.com", "acme.my.salesforce.com"])
    async def test_however_it_is_written(self, written: str, sent: list[httpx.Request]) -> None:
        await call(tools_in("salesforce")[0](), instance_url=written)
        assert str(sent[0].url).startswith(f"{self.ORG}/services/data/")

    @taking("salesforce", "instance_url")
    @pytest.mark.parametrize("held_by", ["connection", "setting", "env"])
    async def test_the_configured_org_comes_first(
        self, cls: type[Tool], held_by: str, sent: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        own = "https://crm.client.test"  # used as written, whatever its domain
        if held_by == "connection":
            tool = cls(
                integration=connection(monkeypatch, "salesforce", security_token="from-connection", instance_url=own)
            )
        elif held_by == "setting":
            tool = cls(security_token=LOGIN, instance_url=own)
        else:
            monkeypatch.setenv("SALESFORCE_INSTANCE_URL", own)
            tool = cls()
        await refuses(tool, "instance_url", [self.ORG, *lookalikes(own)], sent)
        await call(tool)
        await call(tool, instance_url=own)
        assert [request.url.host for request in sent] == ["crm.client.test"] * 2
        login = "from-connection" if held_by == "connection" else LOGIN
        assert {request.headers["authorization"] for request in sent} == {f"Bearer {login}"}

    async def test_a_connection_that_holds_no_org(
        self, sent: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The argument names it, and the variable that goes with the env token has no say."""
        monkeypatch.setenv("SALESFORCE_INSTANCE_URL", "https://other.my.salesforce.com")
        tool = tools_in("salesforce")[0](integration=connection(monkeypatch, "salesforce", security_token="t"))
        await call(tool, instance_url=self.ORG)
        assert sent[0].url.host == "acme.my.salesforce.com"

    @pytest.mark.parametrize("credentials", [{}, {"instance_url": "https://other.my.salesforce.com"}])
    async def test_env_token_uses_env_org_when_connection_has_no_token(
        self, credentials: dict[str, str], sent: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from timbal.tools import SalesforceQuery

        monkeypatch.setenv("SALESFORCE_INSTANCE_URL", self.ORG)
        tool = SalesforceQuery(integration=connection(monkeypatch, "salesforce", **credentials))
        await call(tool)
        (request,) = sent
        assert origin(request.url) == self.ORG
        assert request.headers["authorization"] == f"Bearer {LOGIN}"

    @pytest.mark.parametrize("held_by", ["setting", "env"])
    async def test_proxy_receives_the_configured_org(
        self, held_by: str, sent: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from timbal.tools import SalesforceQuery

        monkeypatch.delenv("SALESFORCE_SECURITY_TOKEN")
        proxy = AsyncMock(return_value={"records": []})
        monkeypatch.setattr("timbal.core.tool.execute_tool_proxy", proxy)
        if held_by == "setting":
            tool = SalesforceQuery(instance_url=self.ORG)
        else:
            monkeypatch.setenv("SALESFORCE_INSTANCE_URL", self.ORG)
            tool = SalesforceQuery()
        soql = "SELECT Id FROM Account"
        result = await tool(soql=soql).collect()
        assert result.output == {"records": []}
        proxy.assert_awaited_once_with(tool.name, {"instance_url": self.ORG, "soql": soql, "all_rows": False})
        assert sent == []

    @pytest.mark.parametrize(
        ("configured", "given", "error"),
        [
            (ORG, "https://other.my.salesforce.com", "Nothing was sent"),
            ("https://user:pw@acme.my.salesforce.com", None, "without userinfo"),
            (f"{ORG}?key=abc", None, "without userinfo"),
        ],
    )
    async def test_proxy_rejects_an_org_mismatch_or_embedded_secrets(
        self, configured: str, given: str | None, error: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from timbal.tools import SalesforceQuery

        monkeypatch.delenv("SALESFORCE_SECURITY_TOKEN")
        proxy = AsyncMock(return_value={})
        monkeypatch.setattr("timbal.core.tool.execute_tool_proxy", proxy)
        tool = SalesforceQuery(instance_url=configured)
        result = await tool(soql="SELECT Id FROM Account", instance_url=given).collect()
        proxy.assert_not_awaited()
        assert error in result.error["message"]

    @taking("salesforce", "instance_url")
    def test_required_only_schema_keeps_the_org_when_needed(self, cls: type[Tool]) -> None:
        tool = cls(schema_params_mode="required")
        assert "instance_url" in tool.openai_responses_schema["parameters"]["properties"]
        configured = cls(schema_params_mode="required", instance_url=self.ORG)
        assert "instance_url" not in configured.format_params_model_schema()["properties"]

    async def test_callable_org_default_does_not_hide_the_argument(self, sent: list[httpx.Request]) -> None:
        from timbal.tools import SalesforceQuery

        tool = SalesforceQuery(schema_params_mode="required", default_params={"instance_url": lambda: None})
        assert "instance_url" in tool.format_params_model_schema()["properties"]
        result = await tool(soql="SELECT Id FROM Account", instance_url=self.ORG).collect()
        assert result.error is None
        assert origin(sent[0].url) == self.ORG
        fixed = SalesforceQuery(schema_params_mode="required", default_params={"instance_url": self.ORG})
        assert "instance_url" not in fixed.format_params_model_schema()["properties"]

    def test_required_only_schema_honors_explicit_filters(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from timbal.tools import SalesforceQuery

        tool = SalesforceQuery(schema_params_mode="required", schema_include_params=["all_rows"])
        assert set(tool.format_params_model_schema()["properties"]) == {"soql", "all_rows", "instance_url"}
        tool = SalesforceQuery(
            schema_params_mode="required", schema_include_params=["all_rows"], schema_exclude_params=["instance_url"]
        )
        assert set(tool.format_params_model_schema()["properties"]) == {"soql", "all_rows"}
        monkeypatch.setenv("SALESFORCE_INSTANCE_URL", self.ORG)
        tool = SalesforceQuery(schema_params_mode="required")
        assert set(tool.format_params_model_schema()["properties"]) == {"soql"}
        # A connection can supply its own token without an org, even when the environment has both.
        tool = SalesforceQuery(schema_params_mode="required", integration=Integration("salesforce", "1"))
        assert set(tool.format_params_model_schema()["properties"]) == {"soql", "instance_url"}

    async def test_no_org_at_all(self, sent: list[httpx.Request]) -> None:
        with pytest.raises(ValueError, match="instance_url required"):
            await call(tools_in("salesforce")[0]())
        assert sent == []


class TestElasticsearch:
    OWN = "https://search.client.test:9200"

    @pytest.mark.parametrize("held_by", ["setting", "env", "argument"])
    async def test_connection_without_endpoint(
        self, held_by: str, sent: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from timbal.tools import ElasticsearchListIndices

        if held_by == "env":
            monkeypatch.setenv("ELASTICSEARCH_HOST", self.OWN)
        tool = ElasticsearchListIndices(
            integration=connection(monkeypatch, "elasticsearch", api_key="connection-key"),
            host=self.OWN if held_by == "setting" else None,
        )
        if held_by != "argument":
            await refuses(tool, "host", ["https://other.client.test"], sent)
        await call(tool, host=self.OWN if held_by == "argument" else None)
        (request,) = sent
        assert origin(request.url) == self.OWN
        assert request.headers["authorization"] == "ApiKey connection-key"

    @taking("elasticsearch", "host")
    @pytest.mark.parametrize("held_by", ["connection", "setting", "env"])
    async def test_the_configured_cluster_is_the_only_one(
        self, cls: type[Tool], held_by: str, sent: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if held_by == "connection":
            tool = cls(integration=connection(monkeypatch, "elasticsearch", api_key=LOGIN, endpoint=self.OWN))
        elif held_by == "setting":
            tool = cls(api_key=LOGIN, host=self.OWN)
        else:
            monkeypatch.setenv("ELASTICSEARCH_HOST", self.OWN)
            tool = cls()
        others = ["https://search.client.test:9201", "https://search.client.test"]
        await refuses(tool, "host", [*others, *lookalikes(self.OWN)], sent)
        await call(tool)
        await call(tool, host=f"{self.OWN}/")
        assert [str(request.url).startswith(f"{self.OWN}/") for request in sent] == [True, True]
        assert {request.headers["authorization"] for request in sent} == {f"ApiKey {LOGIN}"}

    @taking("elasticsearch", "host")
    async def test_without_one_the_argument_names_it(self, cls: type[Tool], sent: list[httpx.Request]) -> None:
        await call(cls(), host=self.OWN)
        await call(cls(), host="search.client.test:9200/")
        assert [origin(request.url) for request in sent] == [self.OWN, self.OWN]


class TestPinecone:
    @taking("pinecone", "index_host")
    async def test_only_a_pinecone_index(self, cls: type[Tool], sent: list[httpx.Request]) -> None:
        host = "docs-x1.svc.us-east1.pinecone.io"
        bare = ["evil.test", f"{host}.evil.test", f"{host}@evil.test", f"evil.test/{host}", "evil.test#.pinecone.io"]
        await refuses(cls(), "index_host", [*bare, *lookalikes(f"https://{host}")], sent)
        await call(cls(), index_host=host)
        await call(cls(), index_host=f"https://{host}")
        assert [(request.url.scheme, request.url.host) for request in sent] == [("https", host)] * 2
        assert sent[0].headers["api-key"] == LOGIN


class TestSlack:
    FILE = "https://files.slack.com/files-pri/T0-F0/download/a.pdf?t=1"

    async def test_only_a_file_on_slack(self, sent: list[httpx.Request]) -> None:
        from timbal.tools import SlackDownloadFile

        external = "https://docs.example.com/document/d/1"  # what Slack gives for a file kept elsewhere
        wrong = [external, *lookalikes("https://files.slack.com"), *lookalikes("https://slack.com")]
        await refuses(SlackDownloadFile(), "url_private", wrong, sent)
        for right in (self.FILE, "https://slack.com/files/x", "https://acme.slack.com/files/x"):
            await call(SlackDownloadFile(), url_private=right)
        assert str(sent[0].url) == self.FILE
        assert [request.headers["authorization"] for request in sent] == [f"Bearer {LOGIN}"] * 3

    async def test_a_redirect_elsewhere_takes_no_token(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from timbal.tools import SlackDownloadFile

        hops = {
            "/files-pri/T0-F0/download/a.pdf": "https://files.slack.com/moved",
            "/moved": "https://cdn.test/a.pdf",
        }
        seen: list[tuple[str, str | None]] = []

        async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
            seen.append((request.url.host, request.headers.get("authorization")))
            if request.url.path in hops:
                return httpx.Response(302, headers={"location": hops[request.url.path]})
            return httpx.Response(200, content=b"pdf")

        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
        assert (await call(SlackDownloadFile(), url_private=self.FILE))["data"] == "cGRm"
        assert seen == [
            ("files.slack.com", f"Bearer {LOGIN}"),
            ("files.slack.com", f"Bearer {LOGIN}"),
            ("cdn.test", None),
        ]


class TestCoverManager:
    @pytest.mark.parametrize("method", ["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def test_only_its_own_server(self, method: str, sent: list[httpx.Request]) -> None:
        from timbal.tools import CoverManagerRequest

        root = "https://www.covermanager.com"
        wrong = [*lookalikes(root), "https://covermanager.com/api", "HTTPS://evil.test/api"]
        await refuses(CoverManagerRequest(), "path", wrong, sent, method=method)
        for right in ("/api/reserv/reserv?a=1", "api/reserv/reserv?a=1", f"{root}/api/reserv/reserv?a=1"):
            await call(CoverManagerRequest(), method=method, path=right)
        assert {str(request.url) for request in sent} == {f"{root}/api/reserv/reserv?a=1"}
        assert {request.headers.get("apikey") for request in sent} == {None if method == "GET" else LOGIN}

    @pytest.mark.parametrize("path", [".evil.test/api", "@evil.test/api", ":1@evil.test/api", "//evil.test/api"])
    async def test_a_path_cannot_extend_the_host(self, path: str, sent: list[httpx.Request]) -> None:
        from timbal.tools import CoverManagerRequest

        await call(CoverManagerRequest(), method="POST", path=path)
        assert sent[0].url.host == "www.covermanager.com"


class TestHiggsfield:
    @taking("higgsfield", "model")
    async def test_model_checked_before_credentials_or_proxy(
        self, cls: type[Tool], sent: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HF_KEY")
        proxy = AsyncMock(return_value={"request_id": "job"})
        resolve = AsyncMock(return_value={})
        monkeypatch.setattr("timbal.core.tool.execute_tool_proxy", proxy)
        monkeypatch.setattr(Integration, "resolve", resolve)
        tool = cls(integration=Integration("higgsfield", "1"))
        args = required_arguments(tool)
        if cls.__name__ == "HiggsfieldLipsync":
            args["text"] = "hi"
        args["model"] = "http://platform.higgsfield.ai/vendor/model"
        result = await tool(**args).collect()
        resolve.assert_not_awaited()
        proxy.assert_not_awaited()
        assert "Nothing was sent" in result.error["message"]
        assert sent == []

        args["model"] = "vendor/model"
        result = await tool(**args).collect()
        assert result.output == {"request_id": "job"}
        proxy.assert_awaited_once()
        assert proxy.await_args.args[1]["model"] == "vendor/model"

    @taking("higgsfield", "model")
    async def test_only_its_own_server(self, cls: type[Tool], sent: list[httpx.Request]) -> None:
        root = "https://platform.higgsfield.ai"
        said = {"text": "hi"} if cls.__name__ == "HiggsfieldLipsync" else {}  # it wants a text or an audio
        await refuses(cls(), "model", lookalikes(root), sent, **said)
        for right in ("vendor/model/v1", "/vendor/model/v1", f"{root}/vendor/model/v1"):
            sent.clear()
            await call(cls(), model=right, **said)
            assert str(sent[0].url) == f"{root}/vendor/model/v1"
            assert {request.url.host for request in sent} == {"platform.higgsfield.ai"}


@pytest.mark.parametrize("cls", tools_in("scraperapi"), ids=lambda cls: cls.__name__)
async def test_scraperapi_never_in_the_clear(cls: type[Tool], sent: list[httpx.Request]) -> None:
    await call(cls())
    assert {request.url.scheme for request in sent} == {"https"}


class TestAddress:
    def test_a_host_and_the_names_under_it_are_two_things(self) -> None:
        assert provider_url("https://slack.com/x", "slack.com", provider="Slack").path == "/x"
        with pytest.raises(ValueError, match=r"only to https://slack\.com, not to https://files\.slack\.com\."):
            provider_url("https://files.slack.com", "slack.com", provider="Slack")
        with pytest.raises(ValueError, match=r"only to https://\*\.slack\.com, not to https://slack\.com\."):
            provider_url("https://slack.com", ".slack.com", provider="Slack")

    def test_the_message_names_the_host_alone(self) -> None:
        with pytest.raises(ValueError) as refused:
            provider_url("https://ana:pw@evil.test/a?token=abc", "slack.com", provider="Slack")
        assert "evil.test" in str(refused.value)
        assert "pw" not in str(refused.value) and "abc" not in str(refused.value)

    @pytest.mark.parametrize(
        ("given", "own", "used"),
        [
            (None, "es.test:9200", "https://es.test:9200"),
            ("https://es.test:9200", "es.test:9200", "https://es.test:9200"),
            ("https://ES.test:443/", "https://es.test", "https://es.test"),
            ("", "https://es.test/prefix/", "https://es.test/prefix"),
            ("https://any.test/", None, "https://any.test"),
            (None, None, None),
            ("", "", None),
        ],
    )
    def test_own_address(self, given: str | None, own: str | None, used: str | None) -> None:
        assert login_address(given, own, provider="Elasticsearch") == used

    @pytest.mark.parametrize(
        ("given", "asked"),
        [
            ("https://es.test:9201", "https://es.test:9201"),
            ("http://es.test:9200", "http://es.test:9200"),
            ("https://es.test", "https://es.test"),
            ("https://ana:pw@evil.test/a?token=abc", "https://evil.test"),
            ("https://es.test:9200/other", "another path there"),
            ("https://xn--zzzzzz.test", "https://xn--zzzzzz.test"),
            ("https://", "an invalid address"),
            ("https://es.test:port", "an invalid address"),
        ],
    )
    def test_the_message_tells_the_two_addresses_apart(self, given: str, asked: str) -> None:
        with pytest.raises(ValueError) as refused:
            login_address(given, "https://ana:pw@es.test:9200/prefix", provider="Elasticsearch")
        assert str(refused.value) == (
            "Elasticsearch tools send their login only to the address they are configured with, "
            f"https://es.test:9200, not to {asked}. Nothing was sent."
        )

    @pytest.mark.parametrize("name", ["xn--bcher-kva", "xn--zzzzzz"])
    def test_an_encoded_name_is_called_as_it_was_checked(self, name: str) -> None:
        """Decoded, the first is another text and the second is an error."""
        url = f"https://{name}.example.com"
        assert login_address(url, None, ".example.com", provider="Test") == url
        assert login_address(url, url, provider="Test") == url
        assert origin(url_on(url, "/x", provider="Test")) == url

    def test_a_url_in_the_query_is_not_the_address(self) -> None:
        url = url_on("https://api.test", "/x?callback=https://client.test/y", provider="Test")
        assert (url.host, url.path) == ("api.test", "/x")
