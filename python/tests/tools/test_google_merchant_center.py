"""Google Merchant Center tools against a simulated Merchant API.

No network: requests stop at httpx's transport. The answers copy the examples of Google's documentation, with made-up
values. They were not recorded from an account.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
import timbal.tools
from pydantic import SecretStr, ValidationError
from timbal.core.tool import Tool
from timbal.platform.integrations import Integration
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider
from timbal.tools import google_merchant_center as gmc
from timbal.tools.google_merchant_center import GoogleMerchantError

TOKEN = "ya29.made-up-token"
ACCOUNT = "123456789"
SOURCE = f"accounts/{ACCOUNT}/dataSources/104628"
#: en~US~sku123 in unpadded base64url
SKU = "ZW5-VVN-c2t1MTIz"

TOOLS = [
    cls
    for name, cls in sorted(vars(gmc).items())
    if isinstance(cls, type) and issubclass(cls, Tool) and name.startswith("GoogleMerchant")
]
WRITERS = {
    "GoogleMerchantInsertProduct",
    "GoogleMerchantUpdateProduct",
    "GoogleMerchantDeleteProduct",
    "GoogleMerchantCreateDataSource",
}
#: Arguments that take every tool to its first request.
ARGUMENTS: dict[str, dict[str, Any]] = {
    "GoogleMerchantGetProduct": {"product_id": "en~US~sku123"},
    "GoogleMerchantGetProductStatus": {"product_id": "en~US~sku123"},
    "GoogleMerchantListLocalInventory": {"product_id": "en~US~sku123"},
    "GoogleMerchantInsertProduct": {
        "product": {"offerId": "sku123", "contentLanguage": "en", "feedLabel": "US"},
        "data_source": "104628",
    },
    "GoogleMerchantUpdateProduct": {
        "product_id": "en~US~sku123",
        "product": {"productAttributes": {"title": "Mug"}},
        "data_source": "104628",
    },
    "GoogleMerchantDeleteProduct": {"product_id": "en~US~sku123", "data_source": "104628"},
    "GoogleMerchantGetDatafeed": {"datafeed_id": "104628"},
    "GoogleMerchantCreateDataSource": {"display_name": "API"},
    "GoogleMerchantGetPerformanceReport": {"start_date": "2026-11-01", "end_date": "2026-11-30"},
    "GoogleMerchantRunReportQuery": {"query": "SELECT id FROM product_view"},
}

PRODUCT = {
    "name": f"accounts/{ACCOUNT}/products/en~US~sku123",
    "base64EncodedName": f"accounts/{ACCOUNT}/products/{SKU}",
    "offerId": "sku123",
    "contentLanguage": "en",
    "feedLabel": "US",
    "dataSource": SOURCE,
    "productAttributes": {
        "title": "Classic Cotton T-Shirt",
        "link": "https://www.example.com/p/sku123",
        "price": {"amountMicros": "15990000", "currencyCode": "USD"},
    },
    "productStatus": {
        "destinationStatuses": [{"reportingContext": "SHOPPING_ADS", "disapprovedCountries": ["US"]}],
        "itemLevelIssues": [
            {
                "code": "invalid_gtin",
                "severity": "DISAPPROVED",
                "resolution": "merchant_action",
                "attribute": "gtins",
                "reportingContext": "SHOPPING_ADS",
                "description": "Invalid GTIN",
                "applicableCountries": ["US"],
            }
        ],
    },
}

Reply = httpx.Response | Exception


def ok(body: Any = None) -> httpx.Response:
    return httpx.Response(200, json=body if body is not None else {})


def refusal(status: int, code: str, message: str, reason: str | None = None, **headers: str) -> httpx.Response:
    error: dict[str, Any] = {"code": status, "message": message, "status": code}
    if reason:
        error["details"] = [
            {
                "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                "reason": "unauthorized",
                "domain": "merchantapi.googleapis.com",
                "metadata": {"REASON": reason},
            }
        ]
    return httpx.Response(status, json={"error": error}, headers=headers)


NOT_REGISTERED = (
    "GCP project with id made-up-project and number 123456789012 is not registered with the merchant account. "
    "Follow these steps https://developers.google.com/merchant/api/guides/quickstart#register_as_a_developer to "
    "register the GCP project with the merchant account then try calling the API again in 5 minutes."
)


class Google:
    """Answers the requests in order, and keeps them."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Reply] = []
        self.waits: list[float] = []

    def answers(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    @property
    def calls(self) -> list[str]:
        return [f"{request.method} {request.url.raw_path.decode().split('?')[0]}" for request in self.requests]

    def params(self, index: int = -1) -> dict[str, str]:
        return dict(self.requests[index].url.params)

    def sent(self, index: int = -1) -> Any:
        return json.loads(self.requests[index].content)


@pytest.fixture
def google(monkeypatch: pytest.MonkeyPatch) -> Google:
    simulated = Google()

    async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
        simulated.requests.append(request)
        assert request.url.host == "merchantapi.googleapis.com"
        assert simulated.replies, f"unexpected request: {request.method} {request.url}"
        reply = simulated.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def sleep(seconds: float) -> None:
        simulated.waits.append(seconds)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(gmc, "asyncio", type("NoWait", (), {"sleep": staticmethod(sleep)}))
    return simulated


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("integration"):
        return
    monkeypatch.setenv("GOOGLE_MERCHANT_CENTER_ACCESS_TOKEN", TOKEN)
    monkeypatch.setenv("GOOGLE_MERCHANT_ID", ACCOUNT)


async def call(tool: Tool, **arguments: Any) -> Any:
    """Validate the arguments as a model's would be, and run the handler."""
    params = tool.params_model.model_validate(arguments)
    return await tool.handler(**{name: getattr(params, name) for name in type(params).model_fields})


def integration(monkeypatch: pytest.MonkeyPatch, **holds: str) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("google_merchant_center", "1")


# ---------------------------------------------------------------------------
# The set of tools
# ---------------------------------------------------------------------------


class TestTools:
    def test_exported(self) -> None:
        assert len(TOOLS) == 17
        for cls in TOOLS:
            assert cls.__name__ in timbal.tools.__all__
            assert getattr(timbal.tools, cls.__name__) is cls

    def test_only_the_readers_are_read_only(self) -> None:
        assert {cls.__name__ for cls in TOOLS if not cls().read_only} == WRITERS

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_token_is_not_an_argument_and_config_masks_it(self, cls: type[Tool]) -> None:
        tool = cls(token=SecretStr(TOKEN))
        assert not {"token", "integration"} & set(tool.params_model.model_fields)
        assert TOKEN not in json.dumps(tool.get_config(), default=str)
        assert TOKEN not in repr(tool)

    def test_config_keeps_the_settings(self) -> None:
        config = gmc.GoogleMerchantInsertProduct(default_merchant_id="1", default_data_source="2").get_config()
        assert {"integration", "token", "default_merchant_id", "default_data_source"} <= set(config)
        assert "default_merchant_id" not in gmc.GoogleMerchantListAccounts().get_config()

    def test_nothing_calls_the_content_api(self) -> None:
        package = Path(timbal.tools.__file__).parents[1]
        assert not [path for path in package.rglob("*.py") if "shoppingcontent" in path.read_text(encoding="utf-8")]


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------


class TestLogin:
    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    async def test_every_tool_sends_it_in_the_header_only(self, google: Google, cls: type[Tool]) -> None:
        google.answers(ok())
        await call(cls(), **ARGUMENTS.get(cls.__name__, {}))
        [request] = google.requests
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        assert TOKEN not in str(request.url)

    async def test_the_field_wins_over_the_integration(self, google: Google, monkeypatch: pytest.MonkeyPatch) -> None:
        google.answers(ok())
        connection = integration(monkeypatch, token="other")
        await call(gmc.GoogleMerchantListAccounts(integration=connection, token=SecretStr(TOKEN)))
        assert google.requests[0].headers["authorization"] == f"Bearer {TOKEN}"

    async def test_the_integration_wins_over_the_environment(
        self, google: Google, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        google.answers(ok())
        await call(gmc.GoogleMerchantListAccounts(integration=integration(monkeypatch, token="other")))
        assert google.requests[0].headers["authorization"] == "Bearer other"

    async def test_the_environment_does_not_complete_an_integration(
        self, google: Google, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValueError, match="credentials not found"):
            await call(gmc.GoogleMerchantListAccounts(integration=integration(monkeypatch)))
        assert not google.requests

    async def test_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GOOGLE_MERCHANT_CENTER_ACCESS_TOKEN")
        with pytest.raises(ValueError, match="GOOGLE_MERCHANT_CENTER_ACCESS_TOKEN"):
            await call(gmc.GoogleMerchantListAccounts())

    async def test_a_token_that_httpx_would_repeat_is_refused(self, google: Google) -> None:
        with pytest.raises(ValueError) as caught:
            await call(gmc.GoogleMerchantListAccounts(token=SecretStr(f"{TOKEN}\n{TOKEN}")))
        assert TOKEN not in str(caught.value)
        assert not google.requests

    @pytest.mark.parametrize(
        "reply",
        [ok(PRODUCT), refusal(401, "UNAUTHENTICATED", NOT_REGISTERED), httpx.ReadError("cut")],
        ids=["success", "refused", "cut"],
    )
    async def test_it_is_not_in_the_output_the_trace_or_the_logs(
        self, google: Google, reply: Reply, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
    ) -> None:
        caplog.set_level(logging.DEBUG)
        provider = InMemoryTracingProvider.configured(_storage={})
        google.answers(reply)
        tool = gmc.GoogleMerchantGetProduct(token=SecretStr(TOKEN), tracing_provider=provider)
        output = await tool(product_id="en~US~sku123").collect()
        assert len(google.requests) == 1
        [trace] = provider._storage.values()
        [span] = trace.values()
        out, err = capfd.readouterr()
        for text in (output.model_dump_json(), json.dumps(span.model_dump(), default=str), caplog.text, out, err):
            assert TOKEN not in text


class TestMerchantId:
    async def test_argument_then_tool_then_environment(self, google: Google) -> None:
        google.answers(ok(), ok(), ok())
        tool = gmc.GoogleMerchantListProducts(default_merchant_id="222")
        await call(tool, merchant_id="111")
        await call(tool)
        await call(gmc.GoogleMerchantListProducts())
        assert [path.split("/")[4] for path in google.calls] == ["111", "222", ACCOUNT]

    async def test_required(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GOOGLE_MERCHANT_ID")
        with pytest.raises(ValueError, match="Merchant ID is required"):
            await call(gmc.GoogleMerchantListProducts())

    async def test_resource_name(self, google: Google) -> None:
        google.answers(ok())
        await call(gmc.GoogleMerchantGetAccount(), merchant_id="accounts/111")
        assert google.calls == ["GET /accounts/v1/accounts/111"]

    @pytest.mark.parametrize("value", ["1/../2", "me", "1?x=1", "1/products"])
    async def test_nothing_else_reaches_the_address(self, google: Google, value: str) -> None:
        with pytest.raises(ValueError, match="is not a Merchant Center account ID"):
            await call(gmc.GoogleMerchantListProducts(), merchant_id=value)
        assert not google.requests


# ---------------------------------------------------------------------------
# Product ids
# ---------------------------------------------------------------------------


class TestProductId:
    @pytest.mark.parametrize(
        ("given", "encoded"),
        [
            ("en~US~sku123", SKU),
            ("en~US~sku/123", "ZW5-VVN-c2t1LzEyMw"),  # Google's own example
            ("ZW5-VVN-c2t1LzEyMw", "ZW5-VVN-c2t1LzEyMw"),
            (f"accounts/{ACCOUNT}/products/en~US~sku123", SKU),
            (f"accounts/{ACCOUNT}/products/{SKU}", SKU),
            (f"accounts/{ACCOUNT}/productInputs/en~US~sku/123", "ZW5-VVN-c2t1LzEyMw"),
            ("online~en~US~sku123", SKU),
            (" en~US~sku123\n", SKU),
        ],
    )
    async def test_accepted(self, google: Google, given: str, encoded: str) -> None:
        google.answers(ok(PRODUCT))
        await call(gmc.GoogleMerchantGetProduct(), product_id=given)
        assert google.calls == [f"GET /products/v1/accounts/{ACCOUNT}/products/{encoded}"]

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ("online:en:US:sku123", "en~US~sku123"),
            ("local:en:US:sku123", "local~en~US~sku123"),
            ("online:es:ES_OUTLET:a:b:c", "es~ES_OUTLET~a:b:c"),
            ("online:en:US:a~b/c", "en~US~a~b/c"),
        ],
    )
    def test_the_id_of_the_content_api_is_translated(self, old: str, new: str) -> None:
        assert gmc._product_id(old) == (None, new)

    @pytest.mark.parametrize("same", ["en~US~online:es:ES:x", "en~US~a~b", "local~en~US~sku123", "zh-TW~TW~x"])
    def test_an_id_that_looks_like_an_old_one_is_left_alone(self, same: str) -> None:
        assert gmc._product_id(same) == (None, same)

    @pytest.mark.parametrize(
        "given", ["sku123", "", "en~US~", "en~US", "local~en~US", "online:en:US", "US:sku123", "../accounts/1", "c2t1"]
    )
    @pytest.mark.parametrize("cls", [gmc.GoogleMerchantGetProduct, gmc.GoogleMerchantDeleteProduct])
    async def test_anything_else_is_refused(self, google: Google, given: str, cls: type[Tool]) -> None:
        with pytest.raises(ValueError, match="contentLanguage~feedLabel~offerId.*google_merchant_list_products"):
            await call(cls(), product_id=given)
        assert not google.requests

    async def test_a_name_says_its_own_account(self, google: Google) -> None:
        google.answers(ok(PRODUCT))
        await call(gmc.GoogleMerchantGetProduct(), product_id="accounts/222/products/en~US~sku123")
        assert google.calls == [f"GET /products/v1/accounts/222/products/{SKU}"]

    async def test_a_name_and_an_account_that_disagree(self, google: Google) -> None:
        with pytest.raises(ValueError, match="belongs to account 222"):
            await call(
                gmc.GoogleMerchantDeleteProduct(), product_id="accounts/222/products/en~US~sku123", merchant_id="111"
            )
        assert not google.requests


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


LISTS = [
    (gmc.GoogleMerchantListAccounts, {}, "accounts/v1/accounts", "accounts"),
    (gmc.GoogleMerchantListAccountIssues, {}, f"accounts/v1/accounts/{ACCOUNT}/issues", "accountIssues"),
    (gmc.GoogleMerchantListProducts, {}, f"products/v1/accounts/{ACCOUNT}/products", "products"),
    (gmc.GoogleMerchantListProductStatuses, {}, f"products/v1/accounts/{ACCOUNT}/products", "productStatuses"),
    (
        gmc.GoogleMerchantListLocalInventory,
        {"product_id": "en~US~sku123"},
        f"inventories/v1/accounts/{ACCOUNT}/products/{SKU}/localInventories",
        "localInventories",
    ),
    (gmc.GoogleMerchantListDatafeeds, {}, f"datasources/v1/accounts/{ACCOUNT}/dataSources", "dataSources"),
    (gmc.GoogleMerchantListPromotions, {}, f"promotions/v1/accounts/{ACCOUNT}/promotions", "promotions"),
]


@pytest.mark.parametrize(("cls", "arguments", "path", "field"), LISTS, ids=[case[0].__name__ for case in LISTS])
class TestPages:
    async def test_pagination(
        self, google: Google, cls: type[Tool], arguments: dict[str, Any], path: str, field: str
    ) -> None:
        google.answers(ok({"nextPageToken": "next"}), ok())
        first = await call(cls(), **arguments, max_results=7)
        assert first == {field: [], "nextPageToken": "next"}
        assert await call(cls(), **arguments, max_results=7, page_token="next") == {field: []}
        assert google.calls == [f"GET /{path}"] * 2
        assert google.params(0) == {"pageSize": "7"}
        assert google.params(1) == {"pageSize": "7", "pageToken": "next"}


class TestReading:
    @pytest.mark.parametrize("cls", [case[0] for case in LISTS], ids=lambda cls: cls.__name__)
    async def test_a_page_has_something(self, google: Google, cls: type[Tool]) -> None:
        with pytest.raises(ValidationError, match="max_results"):
            await call(cls(), **ARGUMENTS.get(cls.__name__, {}), max_results=0)
        assert not google.requests

    async def test_sub_accounts(self, google: Google) -> None:
        google.answers(ok({"accounts": [{"name": "accounts/5", "accountId": "5", "accountName": "Shop"}]}))
        found = await call(gmc.GoogleMerchantListAccounts(), advanced_account_id="111")
        assert found["accounts"][0]["accountId"] == "5"
        assert google.calls == ["GET /accounts/v1/accounts/111:listSubaccounts"]

    async def test_a_sub_account_needs_no_parent(self, google: Google, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GOOGLE_MERCHANT_ID")
        google.answers(ok({"name": "accounts/5"}), ok({"name": "accounts/5"}))
        assert await call(gmc.GoogleMerchantGetAccount(), account_id="5") == {"name": "accounts/5"}
        await call(gmc.GoogleMerchantGetAccount(), merchant_id="111", account_id="5")
        assert google.calls == ["GET /accounts/v1/accounts/5"] * 2

    async def test_account_issues_in_a_language(self, google: Google) -> None:
        issue = {"name": f"accounts/{ACCOUNT}/issues/home-page-issue", "severity": "CRITICAL"}
        google.answers(ok({"accountIssues": [issue]}))
        found = await call(gmc.GoogleMerchantListAccountIssues(), language_code="es-ES")
        assert found == {"accountIssues": [issue]}
        assert google.params() == {"pageSize": "50", "languageCode": "es-ES"}

    async def test_a_list_of_products_leaves_the_status_out(self, google: Google) -> None:
        google.answers(ok({"products": [PRODUCT]}))
        [product] = (await call(gmc.GoogleMerchantListProducts()))["products"]
        assert product == {k: v for k, v in PRODUCT.items() if k not in ("productStatus", "base64EncodedName")}
        assert google.params() == {"pageSize": "250"}

    async def test_a_product_comes_with_its_status(self, google: Google) -> None:
        google.answers(ok(PRODUCT))
        product = await call(gmc.GoogleMerchantGetProduct(), product_id="en~US~sku123")
        assert product == {k: v for k, v in PRODUCT.items() if k != "base64EncodedName"}

    async def test_statuses(self, google: Google) -> None:
        google.answers(ok({"products": [PRODUCT, {"name": "accounts/1/products/en~US~new"}]}), ok(PRODUCT))
        listed = (await call(gmc.GoogleMerchantListProductStatuses()))["productStatuses"]
        assert listed[0] == {
            "name": PRODUCT["name"],
            "offerId": "sku123",
            "contentLanguage": "en",
            "feedLabel": "US",
            "title": "Classic Cotton T-Shirt",
            "link": "https://www.example.com/p/sku123",
            **PRODUCT["productStatus"],
        }
        assert listed[1] == {"name": "accounts/1/products/en~US~new"}
        assert await call(gmc.GoogleMerchantGetProductStatus(), product_id="en~US~sku123") == listed[0]

    async def test_local_inventory(self, google: Google) -> None:
        store = {
            "name": f"accounts/{ACCOUNT}/products/en~US~sku123/localInventories/store1",
            "account": ACCOUNT,
            "storeCode": "store1",
            "localInventoryAttributes": {"availability": "IN_STOCK", "quantity": "3"},
        }
        google.answers(ok({"localInventories": [store]}))
        found = await call(gmc.GoogleMerchantListLocalInventory(), product_id="en~US~sku123")
        assert found == {"localInventories": [{"storeCode": "store1", "availability": "IN_STOCK", "quantity": "3"}]}

    @pytest.mark.parametrize("given", ["104628", SOURCE])
    async def test_a_data_source(self, google: Google, given: str) -> None:
        google.answers(ok({"name": SOURCE, "input": "API"}))
        assert await call(gmc.GoogleMerchantGetDatafeed(), datafeed_id=given) == {"name": SOURCE, "input": "API"}
        assert google.calls == [f"GET /datasources/v1/{SOURCE}"]

    async def test_a_data_source_does_not_show_the_login_of_its_file(self, google: Google) -> None:
        settings = {
            "frequency": "FREQUENCY_DAILY",
            "fetchUri": "https://ana:hunt@er2@files.example.com/a@b.xml",
            "username": "ana",
            "password": "hunter2",
        }
        source = {"name": SOURCE, "input": "FILE", "fileInput": {"fileInputType": "FETCH", "fetchSettings": settings}}
        google.answers(ok({"dataSources": [source]}), ok(source))
        [listed] = (await call(gmc.GoogleMerchantListDatafeeds()))["dataSources"]
        assert listed == await call(gmc.GoogleMerchantGetDatafeed(), datafeed_id="104628")
        assert listed["fileInput"] == {
            "fileInputType": "FETCH",
            "fetchSettings": {"frequency": "FREQUENCY_DAILY", "fetchUri": "https://files.example.com/a@b.xml"},
        }

    @pytest.mark.parametrize("given", ["feed", "1/../2", "accounts/1/dataSources/x"])
    async def test_not_a_data_source(self, google: Google, given: str) -> None:
        with pytest.raises(ValueError, match="is not a data source"):
            await call(gmc.GoogleMerchantGetDatafeed(), datafeed_id=given)
        assert not google.requests


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


NEW = {
    "offerId": "sku123",
    "contentLanguage": "en",
    "feedLabel": "US",
    "productAttributes": {"title": "Mug", "price": {"amountMicros": "9990000", "currencyCode": "USD"}},
}


class TestInsert:
    @pytest.mark.parametrize("source", ["104628", SOURCE])
    async def test_request(self, google: Google, source: str) -> None:
        google.answers(ok({**NEW, "name": f"accounts/{ACCOUNT}/productInputs/en~US~sku123", "base64EncodedName": "x"}))
        answer = await call(gmc.GoogleMerchantInsertProduct(), product=NEW, data_source=source)
        assert google.calls == [f"POST /products/v1/accounts/{ACCOUNT}/productInputs:insert"]
        assert google.params() == {"dataSource": SOURCE}
        assert google.sent() == NEW
        assert answer == {**NEW, "name": f"accounts/{ACCOUNT}/productInputs/en~US~sku123"}

    async def test_the_data_source_of_the_tool(self, google: Google) -> None:
        google.answers(ok())
        await call(gmc.GoogleMerchantInsertProduct(default_data_source="104628"), product=NEW)
        assert google.params() == {"dataSource": SOURCE}

    async def test_without_a_data_source(self, google: Google) -> None:
        with pytest.raises(ValueError, match="data_source.*google_merchant_list_datafeeds"):
            await call(gmc.GoogleMerchantInsertProduct(), product=NEW)
        assert not google.requests

    async def test_a_product_of_the_content_api_is_refused_with_what_to_change(self, google: Google) -> None:
        old = {
            "offerId": "sku123",
            "contentLanguage": "en",
            "targetCountry": "US",
            "channel": "online",
            "title": "Mug",
            "price": {"value": "9.99", "currency": "USD"},
            "gtin": "9780007350896",
            "shipping": [{"country": "US", "price": {"value": 4.5, "currency": "USD"}}],
        }
        with pytest.raises(ValueError) as caught:
            await call(gmc.GoogleMerchantInsertProduct(), product=old, data_source="104628")
        for text in (
            "Nothing was sent",
            "goes in feedLabel",
            "legacyLocal",
            "title, price, gtin, shipping: attributes go inside productAttributes",
            "price is now {'amountMicros': '9990000', 'currencyCode': 'USD'}",
            "shipping.price is now {'amountMicros': '4500000', 'currencyCode': 'USD'}",
            "gtin is now gtins",
        ):
            assert text in str(caught.value)
        assert not google.requests

    @pytest.mark.parametrize(
        ("change", "text"),
        [
            ({"offerId": ""}, "offerId: required"),
            ({"productStatus": {}, "name": "x"}, "productStatus, name: this cannot be written here"),
            ({"productAttributes": "Mug"}, "productAttributes is an object"),
            ({"productAttributes": {"sizes": ["M"]}}, "sizes is now size"),
            (
                {"productAttributes": {"price": {"value": "12,50", "currency": "USD"}}},
                "'amountMicros': '<amount x 1000",
            ),
        ],
    )
    async def test_other_mistakes(self, google: Google, change: dict[str, Any], text: str) -> None:
        with pytest.raises(ValueError, match=text):
            await call(gmc.GoogleMerchantInsertProduct(), product={**NEW, **change}, data_source="104628")
        assert not google.requests


class TestUpdate:
    async def test_the_mask_lists_what_changes_and_what_is_removed(self, google: Google) -> None:
        google.answers(ok())
        await call(
            gmc.GoogleMerchantUpdateProduct(),
            product_id="online:en:US:sku123",
            product={
                "productAttributes": {"title": "Mug", "identifierExists": False, "salePrice": None},
                "customAttributes": [{"name": "size type", "value": "regular"}, {"name": "season"}],
            },
            data_source="104628",
        )
        assert google.calls == [f"PATCH /products/v1/accounts/{ACCOUNT}/productInputs/{SKU}"]
        assert google.params() == {
            "dataSource": SOURCE,
            "updateMask": "productAttributes.title,productAttributes.identifierExists,productAttributes.salePrice,"
            "customAttributes.size type,customAttributes.season",
        }
        assert google.sent() == {
            "productAttributes": {"title": "Mug", "identifierExists": False},
            "customAttributes": [{"name": "size type", "value": "regular"}],
        }

    async def test_the_data_source_is_the_one_the_product_is_in(self, google: Google) -> None:
        google.answers(ok(PRODUCT), ok())
        await call(
            gmc.GoogleMerchantUpdateProduct(),
            product_id="en~US~sku123",
            product={"productAttributes": {"title": "Mug"}},
        )
        assert google.calls == [
            f"GET /products/v1/accounts/{ACCOUNT}/products/{SKU}",
            f"PATCH /products/v1/accounts/{ACCOUNT}/productInputs/{SKU}",
        ]
        assert google.params()["dataSource"] == SOURCE

    @pytest.mark.parametrize("cls", [gmc.GoogleMerchantUpdateProduct, gmc.GoogleMerchantDeleteProduct])
    async def test_nothing_is_written_without_knowing_the_data_source(self, google: Google, cls: type[Tool]) -> None:
        arguments = {**ARGUMENTS[cls.__name__], "data_source": None}
        google.answers(refusal(404, "NOT_FOUND", "Product not found"), ok({"name": "x"}))
        with pytest.raises(GoogleMerchantError, match="The product en~US~sku123 was not found"):
            await call(cls(), **arguments)
        with pytest.raises(GoogleMerchantError, match="Pass data_source"):
            await call(cls(), **arguments)
        assert {request.method for request in google.requests} == {"GET"}

    @pytest.mark.parametrize(
        ("product", "text"),
        [
            ({}, "nothing to update"),
            ({"productAttributes": {}}, "nothing to update"),
            ({"title": "Mug"}, "title: attributes go inside productAttributes"),
            ({"offerId": "b", "productAttributes": {"title": "a"}}, "offerId: this cannot be written here"),
            ({"targetCountry": "ES", "productAttributes": {"title": "a"}}, "targetCountry: this cannot be written"),
            ({"versionNumber": "2", "productAttributes": {"title": "a"}}, "versionNumber: this cannot be written"),
            ({"productAttributes": {"price": {"value": "1", "currency": "EUR"}}}, "'amountMicros': '1000000'"),
            ({"productAttributes": {"title,productAttributes.price": "a"}}, "cannot be used as the name"),
            ({"customAttributes": [{"name": "a,productAttributes.price"}]}, "cannot be used as the name"),
            ({"customAttributes": {"a": "b"}}, "customAttributes is a list"),
        ],
    )
    async def test_mistakes(self, google: Google, product: dict[str, Any], text: str) -> None:
        with pytest.raises(ValueError, match=text):
            await call(gmc.GoogleMerchantUpdateProduct(), product_id="en~US~sku123", product=product)
        assert not google.requests


class TestOtherWrites:
    async def test_delete(self, google: Google) -> None:
        google.answers(ok(PRODUCT), ok())
        answer = await call(gmc.GoogleMerchantDeleteProduct(), product_id="online:en:US:sku123")
        assert answer == {"deleted": True, "productId": "en~US~sku123", "dataSource": SOURCE}
        assert google.calls[1] == f"DELETE /products/v1/accounts/{ACCOUNT}/productInputs/{SKU}"
        assert google.params() == {"dataSource": SOURCE}
        assert not google.requests[1].content

    async def test_delete_from_another_data_source(self, google: Google) -> None:
        google.answers(httpx.Response(200))
        await call(gmc.GoogleMerchantDeleteProduct(), product_id="en~US~sku123", data_source="9")
        assert google.calls == [f"DELETE /products/v1/accounts/{ACCOUNT}/productInputs/{SKU}"]
        assert google.params() == {"dataSource": f"accounts/{ACCOUNT}/dataSources/9"}

    async def test_create_data_source(self, google: Google) -> None:
        google.answers(ok({"name": SOURCE}), ok({"name": SOURCE}))
        tool = gmc.GoogleMerchantCreateDataSource()
        assert await call(tool, display_name="API") == {"name": SOURCE}
        await call(tool, display_name="British", countries=["GB"], content_language="en", feed_label="GB")
        assert google.calls == [f"POST /datasources/v1/accounts/{ACCOUNT}/dataSources"] * 2
        assert google.sent(0) == {"displayName": "API", "primaryProductDataSource": {}}
        assert google.sent(1) == {
            "displayName": "British",
            "primaryProductDataSource": {"countries": ["GB"], "contentLanguage": "en", "feedLabel": "GB"},
        }

    async def test_a_label_goes_with_a_language(self, google: Google) -> None:
        with pytest.raises(ValueError, match="together"):
            await call(gmc.GoogleMerchantCreateDataSource(), display_name="API", feed_label="GB")
        assert not google.requests


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


class TestReports:
    async def test_totals(self, google: Google) -> None:
        google.answers(ok({"results": [{"productPerformanceView": {"clicks": "4440"}}]}))
        report = await call(
            gmc.GoogleMerchantGetPerformanceReport(),
            start_date="2026-11-01",
            end_date="2026-11-30",
            metrics=["clicks"],
        )
        assert report == {"rows": [{"clicks": "4440"}]}
        assert google.calls == [f"POST /reports/v1/accounts/{ACCOUNT}/reports:search"]
        assert google.sent() == {
            "query": "SELECT clicks FROM product_performance_view WHERE date BETWEEN '2026-11-01' AND '2026-11-30'",
            "pageSize": 100,
        }

    async def test_a_whole_run_is_saved(self, google: Google, tmp_path: Path) -> None:
        google.answers(ok({"results": [{"productPerformanceView": {"clicks": "1"}}]}))
        provider = JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")
        tool = gmc.GoogleMerchantGetPerformanceReport(tracing_provider=provider)
        output = await tool(start_date="2026-11-01", end_date="2026-11-30").collect()
        assert output.output == {"rows": [{"clicks": "1"}]}
        assert "2026-11-01" in (tmp_path / "traces.jsonl").read_text(encoding="utf-8")

    async def test_everything(self, google: Google) -> None:
        row = {"date": {"year": 2026, "month": 11, "day": 1}, "offerId": "sku123", "clicks": "1546"}
        google.answers(ok({"results": [{"productPerformanceView": row}], "nextPageToken": "more"}))
        report = await call(
            gmc.GoogleMerchantGetPerformanceReport(),
            start_date="2026-11-01",
            end_date="2026-11-30",
            metrics=["clicks", "conversion_value"],
            group_by=["date", "offer_id"],
            marketing_method="ORGANIC",
            offer_ids=["sku123", "o'neill"],
            order_by="clicks",
            max_results=5,
            page_token="next",
        )
        assert report == {
            "rows": [{"date": "2026-11-01", "offerId": "sku123", "clicks": "1546"}],
            "nextPageToken": "more",
        }
        assert google.sent() == {
            "query": "SELECT date, offer_id, clicks, conversion_value FROM product_performance_view "
            "WHERE date BETWEEN '2026-11-01' AND '2026-11-30' AND marketing_method = 'ORGANIC' "
            "AND offer_id IN ('sku123', \"o'neill\") ORDER BY clicks DESC",
            "pageSize": 5,
            "pageToken": "next",
        }

    @pytest.mark.parametrize(
        ("change", "text"),
        [
            ({"start_date": "2026-12-01"}, "wrong way round"),
            ({"order_by": "conversions"}, "To sort by conversions"),
            ({"offer_ids": ["a' OR \"b"]}, "cannot be used in a report filter"),
            ({"offer_ids": ["a\\"]}, "cannot be used in a report filter"),
            ({"start_date": "yesterday"}, "start_date"),
            ({"metrics": []}, "metrics"),
            ({"group_by": ["clicks; DROP"]}, "group_by"),
        ],
    )
    async def test_mistakes(self, google: Google, change: dict[str, Any], text: str) -> None:
        arguments = {"start_date": "2026-11-01", "end_date": "2026-11-30", **change}
        with pytest.raises(ValueError, match=text):
            await call(gmc.GoogleMerchantGetPerformanceReport(), **arguments)
        assert not google.requests

    async def test_a_query(self, google: Google) -> None:
        query = "SELECT id, title FROM product_view WHERE aggregated_reporting_context_status = 'PENDING'"
        google.answers(ok({"results": [{"productView": {"id": "en~US~id0", "title": "Mug"}}]}), ok())
        tool = gmc.GoogleMerchantRunReportQuery()
        assert await call(tool, query=query) == {"rows": [{"id": "en~US~id0", "title": "Mug"}]}
        assert google.sent() == {"query": query, "pageSize": 100}
        assert await call(tool, query=query) == {"rows": []}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


async def failure(google: Google, *replies: Reply, write: bool = False) -> GoogleMerchantError:
    google.answers(*replies)
    cls = gmc.GoogleMerchantDeleteProduct if write else gmc.GoogleMerchantGetProduct
    with pytest.raises(GoogleMerchantError) as caught:
        await call(cls(), **ARGUMENTS[cls.__name__])
    assert not google.replies
    return caught.value


class TestErrors:
    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    async def test_the_project_is_not_registered(self, google: Google, cls: type[Tool]) -> None:
        google.answers(refusal(401, "UNAUTHENTICATED", NOT_REGISTERED))
        with pytest.raises(GoogleMerchantError) as caught:
            await call(cls(), **ARGUMENTS.get(cls.__name__, {}))
        assert caught.value.status == 401
        message = str(caught.value)
        assert "whoever owns the project registers it once" in message
        assert "https://developers.google.com/merchant/api/guides/quickstart/registration" in message
        assert "made-up-project" in message
        assert "expired" not in message

    async def test_no_access_to_the_account(self, google: Google) -> None:
        said = "The caller does not have access to the accounts: [123456789]"
        error = await failure(google, refusal(401, "UNAUTHENTICATED", said, "PERMISSION_DENIED_ACCOUNTS"))
        assert (error.status, error.reason) == (401, "PERMISSION_DENIED_ACCOUNTS")
        assert "no access to that Merchant Center account" in str(error)
        assert said in str(error)

    async def test_the_token_expired(self, google: Google) -> None:
        error = await failure(google, refusal(401, "UNAUTHENTICATED", "Request had invalid credentials."))
        assert "expired" in str(error)
        assert "not registered" not in str(error)

    async def test_forbidden(self, google: Google) -> None:
        error = await failure(google, refusal(403, "PERMISSION_DENIED", "Insufficient scopes."))
        assert "https://www.googleapis.com/auth/content" in str(error)
        assert "Insufficient scopes." in str(error)

    async def test_not_found(self, google: Google) -> None:
        error = await failure(google, refusal(404, "NOT_FOUND", "Item not found"))
        assert error.status == 404
        assert "The product en~US~sku123 was not found" in str(error)
        assert "several minutes" in str(error)

    async def test_not_found_when_writing(self, google: Google) -> None:
        error = await failure(google, refusal(404, "NOT_FOUND", "Item not found"), write=True)
        assert "The product en~US~sku123 or its data source was not found" in str(error)

    @pytest.mark.parametrize(
        "reply",
        [
            refusal(410, "ABORTED", "This version was sunset."),
            httpx.Response(410, text="Gone"),
            httpx.Response(404, text="<!DOCTYPE html><title>Error 404 (Not Found)!!1</title>"),  # as v1beta answers
        ],
        ids=["410", "410 without a body", "no such address"],
    )
    @pytest.mark.parametrize("write", [False, True], ids=["read", "write"])
    async def test_the_version_is_gone(self, google: Google, reply: httpx.Response, write: bool) -> None:
        error = await failure(google, reply, write=write)
        assert error.status == reply.status_code
        assert "no longer serves the version" in str(error)
        assert "update Timbal" in str(error)
        assert "<!DOCTYPE" not in str(error)

    async def test_what_google_says_is_kept_within_limits(self, google: Google) -> None:
        error = await failure(google, refusal(400, "INVALID_ARGUMENT", "x" * 5_000, "INVALID_NAME"))
        assert "HTTP 400 (INVALID_NAME): xxx" in str(error)
        assert len(str(error)) < 1_010

    @pytest.mark.parametrize(
        "reply",
        [
            httpx.Response(200, text="<html>Sign in to the Wi-Fi</html>"),
            httpx.Response(200, json=[1]),
            httpx.Response(302, headers={"location": "https://evil.example.com"}),
        ],
        ids=["html", "a list", "redirect"],
    )
    async def test_something_else_answered(self, google: Google, reply: httpx.Response) -> None:
        await failure(google, reply)
        assert len(google.requests) == 1


class TestRetries:
    BUSY = "quota/request_rate_too_high"

    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    async def test_a_read_is_tried_again(self, google: Google, status: int) -> None:
        google.answers(refusal(status, "", self.BUSY), refusal(status, "", self.BUSY), ok(PRODUCT))
        product = await call(gmc.GoogleMerchantGetProduct(), product_id="en~US~sku123")
        assert product["offerId"] == "sku123"
        assert google.waits == [1.0, 2.0]

    async def test_it_waits_what_google_asks_for(self, google: Google) -> None:
        google.answers(refusal(429, "", self.BUSY, **{"Retry-After": "7"}), ok(PRODUCT))
        await call(gmc.GoogleMerchantGetProduct(), product_id="en~US~sku123")
        assert google.waits == [7.0]

    async def test_it_gives_up(self, google: Google) -> None:
        error = await failure(google, *[refusal(429, "RESOURCE_EXHAUSTED", self.BUSY) for _ in range(3)])
        assert error.status == 429
        assert "request limit" in str(error)

    @pytest.mark.parametrize(
        "reply",
        [
            refusal(429, "RESOURCE_EXHAUSTED", "quota/daily_limit_exceeded"),
            refusal(429, "RESOURCE_EXHAUSTED", BUSY, **{"Retry-After": "3600"}),
            refusal(400, "INVALID_ARGUMENT", "bad"),
        ],
        ids=["daily limit", "long wait", "bad request"],
    )
    async def test_no_use_in_trying_again(self, google: Google, reply: httpx.Response) -> None:
        await failure(google, reply)
        assert google.waits == []

    @pytest.mark.parametrize("status", [429, 503])
    async def test_a_write_is_sent_once(self, google: Google, status: int) -> None:
        error = await failure(google, refusal(status, "", self.BUSY), write=True)
        assert len(google.requests) == 1
        assert ("may have been made" in str(error)) == (status == 503)

    async def test_a_long_error_does_not_hide_that_a_write_may_have_been_made(self, google: Google) -> None:
        error = await failure(google, refusal(503, "UNAVAILABLE", "x" * 5_000), write=True)
        assert "xxx..." in str(error)
        assert str(error).endswith("may have been made: read it before trying again.")
        assert len(str(error)) < 1_200

    async def test_a_write_cut_after_leaving_may_have_been_made(self, google: Google) -> None:
        error = await failure(google, httpx.ReadTimeout("slow"), write=True)
        assert "may have been made: read it before trying again" in str(error)

    async def test_a_write_that_never_left_was_not_made(self, google: Google) -> None:
        error = await failure(google, httpx.ConnectError("no route"), write=True)
        assert "Could not reach Google" in str(error)
        assert "may have been made" not in str(error)


@pytest.mark.integration
async def test_google_merchant_integration_list_accounts() -> None:
    token = os.getenv("GOOGLE_MERCHANT_CENTER_ACCESS_TOKEN")
    if not token:
        pytest.skip(
            "Merchant integration: set GOOGLE_MERCHANT_CENTER_ACCESS_TOKEN or configure a platform integration."
        )

    result = await gmc.GoogleMerchantListAccounts(token=SecretStr(token))(max_results=10).collect()
    assert result.error is None
