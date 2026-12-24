"""PrestaShop tools against a simulated shop.

No network: requests stop at httpx's transport. The answers copy what the Webservice source writes, they were not
recorded from a shop.
"""

from __future__ import annotations

import base64
import json
import logging
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import Any

import httpx
import pytest
import timbal.tools
from timbal.core.tool import Tool
from timbal.errors import CredentialNotAvailable
from timbal.platform.integrations import Integration
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.tools import prestashop as ps
from timbal.tools.prestashop import PrestaShopError, PrestaShopFilter

KEY = "MADEUPKEY0123456789ABCDEFGHIJKLM"
BASIC = base64.b64encode(f"{KEY}:".encode()).decode()
SHOP = "https://shop.example.com"

TOOLS = [
    cls
    for name, cls in sorted(vars(ps).items())
    if isinstance(cls, type) and issubclass(cls, Tool) and name.startswith("PrestaShop")
]
READERS = {
    "PrestaShopListAvailableResources",
    "PrestaShopListResource",
    "PrestaShopGetResource",
    "PrestaShopListProducts",
    "PrestaShopGetProduct",
    "PrestaShopListStock",
    "PrestaShopListCategories",
    "PrestaShopGetCategory",
    "PrestaShopListCustomers",
    "PrestaShopGetCustomer",
    "PrestaShopListOrders",
    "PrestaShopGetOrder",
    "PrestaShopListOrderStates",
}

Reply = httpx.Response | Exception


def xml(inner: str, status: int = 200, **headers: str) -> httpx.Response:
    body = f'<?xml version="1.0" encoding="UTF-8"?>\n<prestashop xmlns:xlink="http://www.w3.org/1999/xlink">{inner}'
    return httpx.Response(status, text=f"{body}</prestashop>", headers={"PSWS-Version": "8.2.0", **headers})


def refusal(status: int, code: int, message: str) -> httpx.Response:
    return xml(
        f"<errors><error><code><![CDATA[{code}]]></code><message><![CDATA[{message}]]></message></error></errors>",
        status,
    )


def rows(resource: str, node: str, *ids: int) -> httpx.Response:
    return xml(f"<{resource}>{''.join(f'<{node}><id>{i}</id></{node}>' for i in ids)}</{resource}>")


NO_PATCH = (405, 23, "Method PATCH is not valid")


class Shop:
    """Answers the requests in order, and keeps them."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Reply] = []

    def answers(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    @property
    def calls(self) -> list[str]:
        return [f"{request.method} {request.url.path}" for request in self.requests]

    def params(self, index: int = -1) -> dict[str, str]:
        return dict(self.requests[index].url.params)

    def sent(self, index: int = -1) -> ET.Element:
        """The record of a write."""
        root = ET.fromstring(self.requests[index].content)
        assert root.tag == "prestashop"
        return root[0]


@pytest.fixture
def shop(monkeypatch: pytest.MonkeyPatch) -> Shop:
    simulated = Shop()

    async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
        simulated.requests.append(request)
        assert simulated.replies, f"unexpected request: {request.method} {request.url}"
        reply = simulated.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return simulated


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRESTASHOP_API_KEY", KEY)
    monkeypatch.setenv("PRESTASHOP_SHOP_URL", SHOP)


async def call(tool: Tool, **arguments: Any) -> Any:
    """Validate the arguments as a model's would be, and run the handler."""
    params = tool.params_model.model_validate(arguments)
    return await tool.handler(**{name: getattr(params, name) for name in type(params).model_fields})


def integration(monkeypatch: pytest.MonkeyPatch, **holds: str) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("prestashop", "1")


def leaf_texts(record: ET.Element) -> dict[str, str]:
    return {field.tag: field.text or "" for field in record if not len(field)}


def languages(record: ET.Element, field: str) -> dict[str, str]:
    element = record.find(field)
    assert element is not None
    return {language.attrib["id"]: language.text or "" for language in element}


# ---------------------------------------------------------------------------
# The set of tools
# ---------------------------------------------------------------------------


class TestTools:
    def test_exported(self) -> None:
        assert len(TOOLS) == 22
        for cls in TOOLS:
            assert cls.__name__ in timbal.tools.__all__
            assert getattr(timbal.tools, cls.__name__) is cls

    def test_only_the_readers_are_read_only(self) -> None:
        assert {cls.__name__ for cls in TOOLS if cls().read_only} == READERS

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_neither_the_key_nor_the_address_is_an_argument(self, cls: type[Tool]) -> None:
        assert not {"api_key", "shop_url", "integration"} & set(cls().params_model.model_fields)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_config_masks_the_key(self, cls: Callable[..., Tool]) -> None:
        tool = cls(api_key=KEY, shop_url=SHOP, shop_id=2)
        assert KEY not in json.dumps(tool.get_config(), default=str)
        assert KEY not in repr(tool)


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class TestConnection:
    async def test_the_key_goes_in_the_authorization_header_only(self, shop: Shop) -> None:
        shop.answers(xml("<product><id>1</id></product>"))
        await call(ps.PrestaShopGetProduct(), product_id=1)
        [request] = shop.requests
        assert request.headers["authorization"] == f"Basic {BASIC}"
        assert str(request.url) == f"{SHOP}/api/products/1"

    @pytest.mark.parametrize(
        ("shop_url", "api"),
        [
            ("https://shop.example.com/", "https://shop.example.com/api"),
            ("shop.example.com", "https://shop.example.com/api"),
            ("https://shop.example.com/api/", "https://shop.example.com/api"),
            ("https://example.com/prestashop", "https://example.com/prestashop/api"),
            ("http://localhost:8080", "http://localhost:8080/api"),
        ],
    )
    async def test_address(self, shop: Shop, shop_url: str, api: str) -> None:
        shop.answers(xml("<product><id>1</id></product>"))
        await call(ps.PrestaShopGetProduct(shop_url=shop_url), product_id=1)
        assert str(shop.requests[0].url) == f"{api}/products/1"

    @pytest.mark.parametrize(
        "shop_url",
        [
            f"https://{KEY}@shop.example.com",
            f"https://shop.example.com/api?ws_key={KEY}",
            f"https://shop.example.com/#{KEY}",
            f"ftp://shop.example.com/{KEY}",
        ],
    )
    async def test_an_address_with_more_in_it_is_refused_without_repeating_it(self, shop: Shop, shop_url: str) -> None:
        with pytest.raises(ValueError) as caught:
            await call(ps.PrestaShopGetProduct(shop_url=shop_url), product_id=1)
        assert KEY not in str(caught.value)
        assert not shop.requests

    async def test_fields_win_over_the_integration(self, shop: Shop, monkeypatch: pytest.MonkeyPatch) -> None:
        shop.answers(xml("<product><id>1</id></product>"))
        connection = integration(monkeypatch, api_key="OTHER", shop_url="https://other.example.com")
        await call(ps.PrestaShopGetProduct(integration=connection, api_key=KEY, shop_url=SHOP), product_id=1)
        assert shop.requests[0].headers["authorization"] == f"Basic {BASIC}"
        assert shop.requests[0].url.host == "shop.example.com"

    async def test_integration(self, shop: Shop, monkeypatch: pytest.MonkeyPatch) -> None:
        shop.answers(xml("<product><id>1</id></product>"))
        connection = integration(monkeypatch, api_key="OTHER", shop_url="https://other.example.com")
        await call(ps.PrestaShopGetProduct(integration=connection), product_id=1)
        assert shop.requests[0].url.host == "other.example.com"
        assert BASIC not in shop.requests[0].headers["authorization"]

    async def test_the_environment_does_not_complete_an_integration(
        self, shop: Shop, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connection = integration(monkeypatch, api_key="OTHER")
        with pytest.raises(ValueError, match="shop_url") as caught:
            await call(ps.PrestaShopGetProduct(integration=connection), product_id=1)
        assert not isinstance(caught.value, CredentialNotAvailable)
        assert not shop.requests

    async def test_only_an_absent_connection_can_be_replaced_by_the_platform(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("PRESTASHOP_API_KEY")
        with pytest.raises(ValueError, match="PRESTASHOP_API_KEY") as caught:
            await call(ps.PrestaShopGetProduct(), product_id=1)
        assert not isinstance(caught.value, CredentialNotAvailable)
        monkeypatch.delenv("PRESTASHOP_SHOP_URL")
        with pytest.raises(CredentialNotAvailable):
            await call(ps.PrestaShopGetProduct(), product_id=1)


class TestShopId:
    async def test_argument(self, shop: Shop) -> None:
        shop.answers(rows("products", "product"))
        await call(ps.PrestaShopListProducts(), shop_id=3)
        assert shop.params()["id_shop"] == "3"

    async def test_not_sent_by_default(self, shop: Shop) -> None:
        shop.answers(rows("products", "product"))
        await call(ps.PrestaShopListProducts())
        assert "id_shop" not in shop.params()

    async def test_configured_shop_cannot_be_changed(self, shop: Shop) -> None:
        tool = ps.PrestaShopDeleteProduct(shop_id=2)
        with pytest.raises(ValueError, match="only works on shop 2"):
            await call(tool, product_id=1, shop_id=3)
        assert not shop.requests
        shop.answers(httpx.Response(200))
        await call(tool, product_id=1)
        assert shop.params() == {"id_shop": "2"}

    def test_configured_shop_holds_on_the_platform_too(self) -> None:
        tool = ps.PrestaShopDeleteProduct(shop_id=2)
        assert tool._proxy_params({"product_id": 1, "shop_id": None}) == {"product_id": 1, "shop_id": 2}
        with pytest.raises(ValueError, match="only works on shop 2"):
            tool._proxy_params({"product_id": 1, "shop_id": 3})


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


async def listed(shop: Shop, *filters: dict[str, Any], **arguments: Any) -> dict[str, str]:
    shop.answers(rows("manufacturers", "manufacturer"))
    await call(ps.PrestaShopListResource(), resource="manufacturers", filters=list(filters), **arguments)
    return shop.params()


class TestFilters:
    @pytest.mark.parametrize(
        ("op", "value", "expected"),
        [
            ("equals", "Studio, Design", "Studio, Design"),
            ("equals", 5, "5"),
            ("equals", True, "1"),
            ("equals", 0.00001, "0.00001"),
            ("not_equals", 5, "![5]"),
            ("not_equals", [5, 6], "![5|6]"),
            ("any_of", [1, 5], "[1|5]"),
            ("any_of", ["1,5"], "1,5"),
            ("contains", "mug", "%[mug]%"),
            ("starts_with", "mug", "[mug]%"),
            ("ends_with", "mug", "%[mug]"),
            ("greater_than", 10, ">[10]"),
            ("less_than", 1.5, "<[1.5]"),
            ("between", [1, 10], "[1,10]"),
        ],
    )
    async def test_syntax(self, shop: Shop, op: str, value: Any, expected: str) -> None:
        params = await listed(shop, {"field": "name", "op": op, "value": value})
        assert params["filter[name]"] == expected

    @pytest.mark.parametrize(
        ("op", "value"),
        [
            ("equals", "a]b"),
            ("equals", "[1,5"),
            ("contains", "a\nb"),
            ("equals", "  "),
            ("any_of", ["a|b", "c"]),
            ("any_of", []),
            ("between", [1]),
            ("between", ["a", "b"]),
            ("equals", [1, 2]),
        ],
    )
    async def test_what_prestashop_would_ignore_or_misread_is_refused(self, shop: Shop, op: str, value: Any) -> None:
        with pytest.raises(ValueError):
            await call(
                ps.PrestaShopListResource(),
                resource="manufacturers",
                filters=[{"field": "name", "op": op, "value": value}],
            )
        assert not shop.requests

    @pytest.mark.parametrize("field", ["name]=1&ps_method", "id/../x", "", "a b"])
    async def test_field_names_cannot_carry_other_parameters(self, shop: Shop, field: str) -> None:
        for arguments in ({"filters": [{"field": field, "value": 1}]}, {"fields": [field]}, {"sort_by": field}):
            with pytest.raises(ValueError, match="is not a field name"):
                await call(ps.PrestaShopListResource(), resource="manufacturers", **arguments)
        assert not shop.requests

    async def test_two_filters_on_one_field_are_refused(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="two filters on 'id'"):
            await listed(shop, {"field": "id", "value": 1}, {"field": "id", "value": 2})

    async def test_dates_need_a_flag(self, shop: Shop) -> None:
        params = await listed(shop, {"field": "date_add", "op": "greater_than", "value": "2026-01-01"})
        assert params["date"] == "1"
        assert (await listed(shop, sort_by="date_upd"))["date"] == "1"
        assert "date" not in await listed(shop, {"field": "name", "value": "x"})

    def test_unknown_keys_are_refused(self) -> None:
        with pytest.raises(ValueError):
            PrestaShopFilter.model_validate({"field": "id", "operator": "less_than", "value": 1})


class TestDateRanges:
    @pytest.mark.parametrize(
        ("arguments", "expected"),
        [
            (
                {"created_from": "2026-01-01", "created_to": "2026-01-31"},
                "[2026-01-01 00:00:00,2026-01-31 23:59:59]",
            ),
            ({"created_from": "2026-01-01T10:30"}, "[2026-01-01 10:30:00,9999-12-31 23:59:59]"),
            ({"created_to": "2026-01-01 10:30:00"}, "[1970-01-01 00:00:00,2026-01-01 10:30:00]"),
        ],
    )
    async def test_range(self, shop: Shop, arguments: dict[str, str], expected: str) -> None:
        shop.answers(rows("orders", "order"))
        await call(ps.PrestaShopListOrders(), **arguments)
        assert shop.params()["filter[date_add]"] == expected
        assert shop.params()["date"] == "1"

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"created_from": "yesterday"}, "is not a date"),
            ({"created_from": "2026-01-01T00:00:00+02:00"}, "time zone"),
            ({"created_from": "2026-02-01", "created_to": "2026-01-01"}, "wrong way round"),
        ],
    )
    async def test_refused(self, shop: Shop, arguments: dict[str, str], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(ps.PrestaShopListOrders(), **arguments)
        assert not shop.requests


class TestLists:
    async def test_products(self, shop: Shop) -> None:
        shop.answers(rows("products", "product", 7))
        await call(ps.PrestaShopListProducts(), name="mug", reference="M-1", active=False, category_id=4)
        assert shop.params() == {
            "display": "[id,name,reference,ean13,price,active,id_category_default,id_manufacturer]",
            "sort": "[id_ASC]",
            "limit": "0,21",
            "filter[name]": "%[mug]%",
            "filter[reference]": "M-1",
            "filter[active]": "0",
            "filter[id_category_default]": "4",
        }

    async def test_stock(self, shop: Shop) -> None:
        shop.answers(rows("stock_availables", "stock_available"))
        await call(ps.PrestaShopListStock(), product_ids=[1, 2], less_than=5)
        assert shop.params()["filter[id_product]"] == "[1|2]"
        assert shop.params()["filter[quantity]"] == "<[5]"

    async def test_categories(self, shop: Shop) -> None:
        shop.answers(rows("categories", "category"))
        await call(ps.PrestaShopListCategories(), parent_id=2)
        assert shop.params()["filter[id_parent]"] == "2"

    async def test_customers(self, shop: Shop) -> None:
        shop.answers(rows("customers", "customer"))
        await call(ps.PrestaShopListCustomers(), email="ana@example.com", lastname="Gar")
        assert shop.params()["filter[email]"] == "ana@example.com"
        assert shop.params()["filter[lastname]"] == "%[Gar]%"
        assert shop.params()["sort"] == "[id_DESC]"

    async def test_orders(self, shop: Shop) -> None:
        shop.answers(rows("orders", "order"))
        await call(ps.PrestaShopListOrders(), state_ids=[2, 3], customer_id=9)
        assert shop.params()["filter[current_state]"] == "[2|3]"
        assert shop.params()["filter[id_customer]"] == "9"

    async def test_order_states(self, shop: Shop) -> None:
        shop.answers(rows("order_states", "order_state", 1))
        await call(ps.PrestaShopListOrderStates())
        assert shop.calls == ["GET /api/order_states"]

    @pytest.mark.parametrize(
        ("cls", "argument"), [(ps.PrestaShopListStock, "product_ids"), (ps.PrestaShopListOrders, "state_ids")]
    )
    async def test_an_empty_list_of_ids_does_not_mean_all(
        self, shop: Shop, cls: Callable[..., Tool], argument: str
    ) -> None:
        with pytest.raises(ValueError, match=f"{argument} is empty"):
            await call(cls(), **{argument: []})
        assert not shop.requests

    async def test_pages(self, shop: Shop) -> None:
        shop.answers(rows("products", "product", 1, 2, 3), rows("products", "product", 3))
        first = await call(ps.PrestaShopListProducts(), limit=2)
        assert shop.params()["limit"] == "0,3"
        assert [item["id"] for item in first["items"]] == [1, 2]
        assert (first["count"], first["has_more"], first["next_offset"]) == (2, True, 2)
        second = await call(ps.PrestaShopListProducts(), limit=2, offset=first["next_offset"])
        assert shop.params()["limit"] == "2,3"
        assert second == {"items": [{"id": 3}], "count": 1, "has_more": False, "next_offset": None}

    @pytest.mark.parametrize("empty", ["<products></products>", "<products/>"])
    async def test_nothing_found(self, shop: Shop, empty: str) -> None:
        shop.answers(xml(empty))
        found = await call(ps.PrestaShopListProducts())
        assert found == {"items": [], "count": 0, "has_more": False, "next_offset": None}

    async def test_equal_values_keep_their_order_between_pages(self, shop: Shop) -> None:
        assert (await listed(shop, sort_by="name", descending=True))["sort"] == "[name_DESC,id_DESC]"
        assert (await listed(shop))["sort"] == "[id_ASC]"

    async def test_fields(self, shop: Shop) -> None:
        assert (await listed(shop))["display"] == "full"
        assert (await listed(shop, fields=["name", "id"]))["display"] == "[id,name]"


PRODUCT = (
    "<product><id><![CDATA[1]]></id><price><![CDATA[19.900000]]></price><active><![CDATA[0]]></active>"
    '<ean13></ean13><name><language id="1"><![CDATA[Mug]]></language><language id="2"><![CDATA[Taza]]></language>'
    '</name><associations><categories nodeType="category" api="categories">'
    "<category><id><![CDATA[2]]></id></category><category><id><![CDATA[5]]></id></category></categories>"
    '<images nodeType="image" api="images"/></associations></product>'
)


class TestRecords:
    async def test_record(self, shop: Shop) -> None:
        shop.answers(xml(PRODUCT))
        assert await call(ps.PrestaShopGetProduct(), product_id=1) == {
            "id": 1,
            "price": "19.900000",
            "active": "0",
            "ean13": "",
            "name": {"1": "Mug", "2": "Taza"},
            "associations": {"categories": [{"id": "2"}, {"id": "5"}], "images": []},
        }

    async def test_one_language(self, shop: Shop) -> None:
        shop.answers(xml('<category><id>2</id><name><language id="2">Taza</language></name></category>'))
        record = await call(ps.PrestaShopGetCategory(), category_id=2, language_id=2)
        assert record["name"] == "Taza"
        assert shop.params() == {"language": "2"}

    async def test_a_shop_with_one_language_still_gives_texts_by_language(self, shop: Shop) -> None:
        shop.answers(xml('<category><id>2</id><name><language id="1">Mug</language></name></category>'))
        assert (await call(ps.PrestaShopGetCategory(), category_id=2))["name"] == {"1": "Mug"}

    async def test_a_stray_control_character_does_not_spoil_the_answer(self, shop: Shop) -> None:
        shop.answers(xml("<order><id>1</id><note>a\x0bb</note></order>"))
        assert (await call(ps.PrestaShopGetOrder(), order_id=1))["note"] == "ab"

    async def test_private_fields_are_not_returned(self, shop: Shop) -> None:
        private = "".join(f"<{field}>hidden</{field}>" for field in sorted(ps._PRIVATE_FIELDS))
        record = f"<customer><id>1</id>{private}<email>ana@example.com</email></customer>"
        shop.answers(xml(record), xml(f"<customers>{record}</customers>"))
        assert await call(ps.PrestaShopGetCustomer(), customer_id=1) == {"id": 1, "email": "ana@example.com"}
        found = await call(ps.PrestaShopListResource(), resource="customers")
        assert found["items"] == [{"id": 1, "email": "ana@example.com"}]

    @pytest.mark.parametrize("field", sorted(ps._PRIVATE_FIELDS))
    async def test_private_fields_cannot_be_guessed_with_a_filter(self, shop: Shop, field: str) -> None:
        for arguments in ({"filters": [{"field": field, "value": "a"}]}, {"fields": [field]}, {"sort_by": field}):
            with pytest.raises(ValueError, match="private"):
                await call(ps.PrestaShopListResource(), resource="customers", **arguments)
        assert not shop.requests


class TestAnyResource:
    @pytest.mark.parametrize("resource", ["configurations", "translated_configurations", "images", "search"])
    async def test_refused(self, shop: Shop, resource: str) -> None:
        with pytest.raises(ValueError, match="cannot be read"):
            await call(ps.PrestaShopListResource(), resource=resource)
        with pytest.raises(ValueError, match="cannot be read"):
            await call(ps.PrestaShopGetResource(), resource=resource, record_id=1)
        assert not shop.requests

    @pytest.mark.parametrize("resource", ["products/1", "../admin", "products?ps_method=DELETE", "", "Configurations "])
    async def test_not_a_name(self, shop: Shop, resource: str) -> None:
        with pytest.raises(ValueError):
            await call(ps.PrestaShopGetResource(), resource=resource, record_id=1)
        assert not shop.requests

    async def test_get(self, shop: Shop) -> None:
        shop.answers(xml("<address><id>4</id><city>Girona</city></address>"))
        assert await call(ps.PrestaShopGetResource(), resource="addresses", record_id=4) == {
            "id": 4,
            "city": "Girona",
        }
        assert shop.calls == ["GET /api/addresses/4"]

    async def test_what_the_key_can_do(self, shop: Shop) -> None:
        shop.answers(
            xml(
                '<api shopName="My shop"><products get="true" put="false" post="true" patch="true" delete="false" '
                'head="true"><description>The products</description></products></api>'
            )
        )
        assert await call(ps.PrestaShopListAvailableResources()) == {
            "shop_name": "My shop",
            "version": "8.2.0",
            "resources": {"products": ["GET", "POST", "PATCH"]},
        }


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

BLANK = '<name><language id="1"/><language id="3"/></name>'


class TestCreate:
    async def test_product(self, shop: Shop) -> None:
        shop.answers(xml(f"<product>{BLANK}</product>"), xml("<product><id>9</id></product>", 201))
        created = await call(
            ps.PrestaShopCreateProduct(),
            name="Mug <b> & tea",
            price=0.00001,
            default_category_id=5,
            category_ids=[2, 5],
            description={"1": "One"},
        )
        assert created == {"id": 9}
        assert shop.calls == ["GET /api/products", "POST /api/products"]
        assert shop.params(0) == {"schema": "blank"}
        assert shop.requests[1].headers["content-type"].startswith("application/xml")
        record = shop.sent()
        assert record.tag == "product"
        assert languages(record, "name") == {"1": "Mug <b> & tea", "3": "Mug <b> & tea"}
        assert languages(record, "description") == {"1": "One"}
        texts = leaf_texts(record)
        assert texts["price"] == "0.00001"
        assert texts["active"] == "0"
        assert [element.text for element in record.iterfind("associations/categories/category/id")] == ["5", "2"]
        # What PrestaShop would otherwise blank.
        assert (
            texts.items()
            >= {
                "state": "1",
                "available_for_order": "1",
                "show_price": "1",
                "minimal_quantity": "1",
                "visibility": "both",
                "condition": "new",
                "product_type": "standard",
            }.items()
        )

    async def test_texts_by_language_need_no_other_request(self, shop: Shop) -> None:
        shop.answers(xml("<product><id>9</id></product>", 201))
        await call(ps.PrestaShopCreateProduct(), name={"1": "Mug"}, price=1, default_category_id=2)
        assert shop.calls == ["POST /api/products"]

    @pytest.mark.parametrize("name", [{"es": "Taza"}, {}, {"0": "Taza"}])
    async def test_a_language_is_an_id(self, shop: Shop, name: dict[str, str]) -> None:
        with pytest.raises(ValueError, match="by language id"):
            await call(ps.PrestaShopCreateProduct(), name=name, price=1, default_category_id=2)
        assert not shop.requests

    async def test_a_control_character_is_refused(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="control character"):
            await call(ps.PrestaShopCreateProduct(), name={"1": "a\x00b"}, price=1, default_category_id=2)
        assert not shop.requests

    async def test_category_makes_its_url(self, shop: Shop) -> None:
        shop.answers(xml(f"<category>{BLANK}</category>"), xml("<category><id>9</id></category>", 201))
        await call(ps.PrestaShopCreateCategory(), name="Té & Cafés", parent_id=2)
        assert languages(shop.sent(), "link_rewrite") == {"1": "te-cafes", "3": "te-cafes"}
        assert leaf_texts(shop.sent()) == {"active": "1", "id_parent": "2"}

    async def test_category_whose_name_makes_no_url(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="Give link_rewrite"):
            await call(ps.PrestaShopCreateCategory(), name="茶", parent_id=2)
        assert not shop.requests

    async def test_customer(self, shop: Shop) -> None:
        shop.answers(
            rows("customers", "customer"),
            xml("<customer><id>9</id><passwd>hash</passwd><email>ana@example.com</email></customer>", 201),
        )
        created = await call(ps.PrestaShopCreateCustomer(), firstname="Ana", lastname="Gil", email="ana@example.com")
        assert created == {"id": 9, "email": "ana@example.com"}
        assert shop.params(0)["filter[email]"] == "ana@example.com"
        texts = leaf_texts(shop.sent())
        assert len(texts["passwd"]) >= 24
        assert texts["id_default_group"] == "3"
        assert texts["newsletter"] == "0"
        assert [element.text for element in shop.sent().iterfind("associations/groups/group/id")] == ["3"]

    async def test_customer_whose_email_is_taken(self, shop: Shop) -> None:
        shop.answers(rows("customers", "customer", 4))
        with pytest.raises(ValueError, match="already belongs to customer 4"):
            await call(ps.PrestaShopCreateCustomer(), firstname="Ana", lastname="Gil", email="ana@example.com")
        assert shop.calls == ["GET /api/customers"]


STORED = (
    "<product><id>1</id>"
    '<manufacturer_name notFilterable="true">Studio</manufacturer_name><quantity notFilterable="true">8</quantity>'
    "<reference>M-1</reference><price>19.900000</price><level_depth>2</level_depth>"
    '<name><language id="1">Mug</language><language id="2">Taza</language></name>'
    "<associations><categories><category><id>2</id></category></categories></associations></product>"
)


class TestUpdate:
    async def test_sends_only_what_changes(self, shop: Shop) -> None:
        shop.answers(xml(STORED))
        await call(ps.PrestaShopUpdateProduct(), product_id=1, price=25.5, active=False)
        assert shop.calls == ["PATCH /api/products/1"]
        assert leaf_texts(shop.sent()) == {"id": "1", "price": "25.5", "active": "0"}
        assert shop.sent().find("associations") is None

    async def test_before_8_sends_the_whole_record_back(self, shop: Shop) -> None:
        shop.answers(refusal(*NO_PATCH), xml(STORED), xml(STORED))
        await call(ps.PrestaShopUpdateProduct(), product_id=1, price=25.5, name={"2": "Tazón"}, shop_id=2)
        assert shop.calls == ["PATCH /api/products/1", "GET /api/products/1", "PUT /api/products/1"]
        assert all(shop.params(index) == {"id_shop": "2"} for index in range(3))
        record = shop.sent()
        # Without what PrestaShop computes, and without the associations, which a PUT leaves alone when absent.
        assert leaf_texts(record) == {"id": "1", "reference": "M-1", "price": "25.5"}
        assert languages(record, "name") == {"1": "Mug", "2": "Tazón"}
        assert record.find("associations") is None

    async def test_before_8_does_not_run_the_setters_of_what_does_not_change(self, shop: Shop) -> None:
        """Left out, PrestaShop keeps them. Sent back, position 0 is refused, and the others rewrite other tables."""
        fields = ("id_default_image", "id_default_combination", "position_in_category", "type")
        virtual = "".join(f'<{field} notFilterable="true">0</{field}>' for field in fields)
        stored = xml(f"<product><id>1</id>{virtual}<reference>M-1</reference></product>")
        shop.answers(refusal(*NO_PATCH), stored, xml(STORED))
        await call(ps.PrestaShopUpdateProduct(), product_id=1, active=True)
        assert leaf_texts(shop.sent()) == {"id": "1", "reference": "M-1", "active": "1"}

    async def test_before_8_keeps_the_private_fields_without_returning_them(self, shop: Shop) -> None:
        stored = "<customer><id>1</id><passwd>hash</passwd><secure_key>s</secure_key><company>A</company></customer>"
        shop.answers(refusal(*NO_PATCH), xml(stored), xml(stored))
        updated = await call(ps.PrestaShopUpdateCustomer(), customer_id=1, company="B")
        assert leaf_texts(shop.sent()) == {"id": "1", "passwd": "hash", "secure_key": "s", "company": "B"}
        assert updated == {"id": 1, "company": "A"}

    async def test_a_key_without_patch_does_not_fall_back(self, shop: Shop) -> None:
        shop.answers(refusal(405, 25, "Method PATCH is not allowed for the resource products with this key"))
        with pytest.raises(PrestaShopError, match="The key may not do this"):
            await call(ps.PrestaShopUpdateProduct(), product_id=1, price=25)
        assert shop.calls == ["PATCH /api/products/1"]

    async def test_nothing_to_change(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="Nothing to change"):
            await call(ps.PrestaShopUpdateProduct(), product_id=1)
        assert not shop.requests

    async def test_categories(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="together"):
            await call(ps.PrestaShopUpdateProduct(), product_id=1, category_ids=[2])
        shop.answers(xml(STORED))
        await call(ps.PrestaShopUpdateProduct(), product_id=1, default_category_id=5, category_ids=[2])
        assert [element.text for element in shop.sent().iterfind("associations/categories/category/id")] == ["5", "2"]

    async def test_category(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="its own parent"):
            await call(ps.PrestaShopUpdateCategory(), category_id=4, parent_id=4)
        shop.answers(xml("<category><id>4</id></category>"))
        await call(ps.PrestaShopUpdateCategory(), category_id=4, active=False)
        assert leaf_texts(shop.sent()) == {"id": "4", "active": "0"}

    async def test_customer_email(self, shop: Shop) -> None:
        shop.answers(rows("customers", "customer", 1), xml("<customer><id>1</id></customer>"))
        await call(ps.PrestaShopUpdateCustomer(), customer_id=1, email="ana@example.com")  # their own
        shop.answers(rows("customers", "customer", 1, 4))
        with pytest.raises(ValueError, match="already belongs to customer 4"):
            await call(ps.PrestaShopUpdateCustomer(), customer_id=1, email="ana@example.com")
        assert shop.calls == ["GET /api/customers", "PATCH /api/customers/1", "GET /api/customers"]

    async def test_delete(self, shop: Shop) -> None:
        shop.answers(httpx.Response(200))
        assert await call(ps.PrestaShopDeleteProduct(), product_id=1) == {"id": 1, "deleted": True}
        assert shop.calls == ["DELETE /api/products/1"]


def stock(*stored: tuple[int, int, int]) -> httpx.Response:
    return xml(
        "<stock_availables>"
        + "".join(
            f"<stock_available><id>{i}</id><id_product>1</id_product><id_product_attribute>{combination}"
            f"</id_product_attribute><quantity>{quantity}</quantity></stock_available>"
            for i, combination, quantity in stored
        )
        + "</stock_availables>"
    )


class TestStock:
    async def test_simple_product(self, shop: Shop) -> None:
        shop.answers(stock((30, 0, 8)), xml("<stock_available><id>30</id><quantity>0</quantity></stock_available>"))
        assert await call(ps.PrestaShopUpdateStock(), product_id=1, quantity=0) == {
            "id_product": 1,
            "id_product_attribute": 0,
            "previous_quantity": 8,
            "quantity": 0,
        }
        assert shop.calls == ["GET /api/stock_availables", "PATCH /api/stock_availables/30"]
        assert leaf_texts(shop.sent()) == {"id": "30", "quantity": "0"}

    async def test_the_total_of_a_product_with_combinations_is_not_set(self, shop: Shop) -> None:
        shop.answers(stock((30, 0, 8), (31, 7, 5), (32, 9, 3)))
        with pytest.raises(ValueError, match="one of: 7, 9"):
            await call(ps.PrestaShopUpdateStock(), product_id=1, quantity=4)
        assert shop.calls == ["GET /api/stock_availables"]

    async def test_combination(self, shop: Shop) -> None:
        shop.answers(
            stock((30, 0, 8), (31, 7, 5)),
            xml("<stock_available><id>31</id><quantity>4</quantity></stock_available>"),
        )
        await call(ps.PrestaShopUpdateStock(), product_id=1, quantity=4, combination_id=7)
        assert shop.calls[-1] == "PATCH /api/stock_availables/31"

    async def test_several_shops(self, shop: Shop) -> None:
        shop.answers(stock((30, 0, 8), (40, 0, 2)))
        with pytest.raises(ValueError, match="Give shop_id"):
            await call(ps.PrestaShopUpdateStock(), product_id=1, quantity=4)

    @pytest.mark.parametrize(
        ("stored", "arguments"), [([], {}), ([(30, 0, 8)], {"combination_id": 7})], ids=["product", "combination"]
    )
    async def test_no_stock_kept(self, shop: Shop, stored: list[Any], arguments: dict[str, int]) -> None:
        shop.answers(stock(*stored))
        with pytest.raises(PrestaShopError, match="keeps no stock"):
            await call(ps.PrestaShopUpdateStock(), product_id=1, quantity=4, **arguments)


class TestOrderState:
    ORDER = "<order><id>5</id><current_state>2</current_state></order>"
    STATE = "<order_state><id>4</id></order_state>"

    async def test_change(self, shop: Shop) -> None:
        shop.answers(xml(self.ORDER), xml(self.STATE), xml("<order_history><id>1</id></order_history>", 201))
        changed = await call(ps.PrestaShopUpdateOrderState(), order_id=5, state_id=4)
        assert changed == {"id_order": 5, "previous_state": 2, "current_state": 4, "changed": True}
        assert shop.calls == ["GET /api/orders/5", "GET /api/order_states/4", "POST /api/order_histories"]
        assert leaf_texts(shop.sent()) == {"id_order": "5", "id_order_state": "4"}
        assert shop.params() == {}

    async def test_email(self, shop: Shop) -> None:
        shop.answers(xml(self.ORDER), xml(self.STATE), xml("<order_history><id>1</id></order_history>", 201))
        await call(ps.PrestaShopUpdateOrderState(), order_id=5, state_id=4, send_email=True)
        assert shop.params() == {"sendemail": "1"}

    async def test_same_state(self, shop: Shop) -> None:
        shop.answers(xml(self.ORDER), xml("<order_state><id>2</id></order_state>"))
        result = await call(ps.PrestaShopUpdateOrderState(), order_id=5, state_id=2, send_email=True)
        assert result["changed"] is False
        assert not any(request.method == "POST" for request in shop.requests)

    async def test_missing_state(self, shop: Shop) -> None:
        shop.answers(xml(self.ORDER), httpx.Response(404))
        with pytest.raises(PrestaShopError, match="order_states/99 was not found"):
            await call(ps.PrestaShopUpdateOrderState(), order_id=5, state_id=99)
        assert len(shop.requests) == 2


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

NOT_A_WEBSERVICE = "is not what a PrestaShop Webservice sends"


class TestErrors:
    @pytest.mark.parametrize(
        ("reply", "status", "message"),
        [
            (httpx.Response(401, text="401 Unauthorized"), 401, "Authorization header"),
            (refusal(401, 18, "Invalid authentication key format"), 401, "refused the key: Invalid authentication"),
            (refusal(401, 26, "Resource of type products is not allowed with this key"), 401, "refused the key"),
            (httpx.Response(404), 404, "products/1 was not found in the shop"),
            (httpx.Response(404, text="<html>Not Found</html>"), 404, "no PrestaShop Webservice at"),
            (httpx.Response(405, text="<html>Not Allowed</html>"), 405, "does not let the GET method"),
            (refusal(503, 22, "The PrestaShop webservice is disabled."), 503, "webservice is disabled"),
            (httpx.Response(503, text="<html>Maintenance</html>"), 503, "maintenance"),
            (refusal(400, 32, "Unable to display this field"), 400, r"\(HTTP 400\): Unable to display"),
            (httpx.Response(500), 500, r"\(HTTP 500\): no reason given"),
            (httpx.Response(200, text="<html>Welcome</html>"), 200, NOT_A_WEBSERVICE),
            (httpx.Response(200, text="<b>Warning</b>: x<?xml version='1.0'?><prestashop/>"), 200, NOT_A_WEBSERVICE),
            (httpx.Response(200), 200, NOT_A_WEBSERVICE),
            (refusal(200, 1, "Something failed"), 200, "Something failed"),
        ],
    )
    async def test_read(self, shop: Shop, reply: httpx.Response, status: int, message: str) -> None:
        shop.answers(reply)
        with pytest.raises(PrestaShopError, match=message) as caught:
            await call(ps.PrestaShopGetProduct(), product_id=1)
        assert caught.value.status == status

    async def test_redirects_are_not_followed(self, shop: Shop) -> None:
        location = "https://www.example.com/es/api/products/1?x=1"
        shop.answers(httpx.Response(302, headers={"location": location}))
        with pytest.raises(PrestaShopError, match=r"redirects to https://www\.example\.com/es, and"):
            await call(ps.PrestaShopGetProduct(), product_id=1)
        assert len(shop.requests) == 1

    async def test_a_record_prestashop_refuses_is_not_repeated(self, shop: Shop) -> None:
        shop.answers(refusal(500, 127, "XML error : String could not be parsed\nOriginal XML : <passwd>hash</passwd>"))
        with pytest.raises(PrestaShopError, match="String could not be parsed") as caught:
            await call(ps.PrestaShopUpdateProduct(), product_id=1, price=2)
        assert "hash" not in str(caught.value)

    async def test_long_messages_are_cut(self, shop: Shop) -> None:
        shop.answers(refusal(400, 1, "x" * 5_000))
        with pytest.raises(PrestaShopError) as caught:
            await call(ps.PrestaShopGetProduct(), product_id=1)
        assert len(str(caught.value)) < 1_100

    @pytest.mark.parametrize(
        ("failure", "unsure"),
        [(httpx.ReadTimeout(""), True), (httpx.ConnectTimeout(""), False), (httpx.ConnectError("refused"), False)],
        ids=["read timeout", "connect timeout", "refused"],
    )
    async def test_a_write_that_may_have_been_made_says_so(self, shop: Shop, failure: Exception, unsure: bool) -> None:
        shop.answers(failure)
        with pytest.raises(PrestaShopError) as caught:
            await call(ps.PrestaShopDeleteProduct(), product_id=1)
        assert ("may have been made" in str(caught.value)) is unsure
        assert len(shop.requests) == 1

    async def test_a_read_that_times_out(self, shop: Shop) -> None:
        shop.answers(httpx.ReadTimeout(""))
        with pytest.raises(PrestaShopError, match=r"Could not reach the shop .*ReadTimeout") as caught:
            await call(ps.PrestaShopGetProduct(), product_id=1)
        assert "may have been made" not in str(caught.value)

    async def test_a_write_with_an_unreadable_answer(self, shop: Shop) -> None:
        shop.answers(httpx.Response(200, text="<b>Notice</b>"))
        with pytest.raises(PrestaShopError, match=f"{NOT_A_WEBSERVICE}.*may have been made"):
            await call(ps.PrestaShopUpdateProduct(), product_id=1, price=2)


class TestTheKeyStaysOut:
    """Whole runs, as an agent makes them: what is stored, logged and shown."""

    @pytest.mark.parametrize(
        "reply",
        [
            xml(PRODUCT),
            refusal(401, 18, f"Invalid key {KEY} ({BASIC})"),
            httpx.Response(302, headers={"location": f"https://{KEY}@shop.example.com/{KEY}/api/?ws_key={KEY}"}),
            httpx.ConnectError(f"failed with {KEY} {BASIC}"),
        ],
        ids=["success", "refused", "redirect", "unreachable"],
    )
    async def test_run(
        self,
        shop: Shop,
        reply: Reply,
        caplog: pytest.LogCaptureFixture,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        caplog.set_level(logging.DEBUG)
        provider = InMemoryTracingProvider.configured(_storage={})
        shop.answers(reply)
        tool = ps.PrestaShopGetProduct(api_key=KEY, shop_url=SHOP, tracing_provider=provider)
        output = await tool(product_id=1).collect()
        assert len(shop.requests) == 1
        [trace] = provider._storage.values()
        [span] = trace.values()
        out, err = capfd.readouterr()
        shown = (output.model_dump_json(), json.dumps(span.model_dump(), default=str), caplog.text, out, err)
        for text in shown:
            assert KEY not in text
            assert BASIC not in text

    async def test_the_password_of_a_new_customer_is_not_stored(self, shop: Shop) -> None:
        provider = InMemoryTracingProvider.configured(_storage={})
        shop.answers(rows("customers", "customer"), xml("<customer><id>9</id><passwd>hash</passwd></customer>", 201))
        tool = ps.PrestaShopCreateCustomer(tracing_provider=provider)
        output = await tool(firstname="Ana", lastname="Gil", email="ana@example.com").collect()
        assert output.status.code == "success"
        password = leaf_texts(shop.sent())["passwd"]
        [trace] = provider._storage.values()
        for span in trace.values():
            assert password not in json.dumps(span.model_dump(), default=str)
        assert password not in output.model_dump_json()
