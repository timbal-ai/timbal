"""WooCommerce tools against a simulated shop.

No network: requests stop at httpx's transport. The records are the examples of WooCommerce's REST documentation, and
the errors copy what WooCommerce 7.9 and 11.4 answer.
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any
from urllib.parse import parse_qsl

import httpx
import pytest
import timbal.tools
from timbal.core.tool import Tool
from timbal.errors import CredentialNotAvailable
from timbal.platform.integrations import Integration
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.tools import woocommerce as wc
from timbal.tools.woocommerce import WooCommerceError

KEY = "ck_madeup0123456789"
SECRET = "cs_madeup9876543210"
BASIC = base64.b64encode(f"{KEY}:{SECRET}".encode()).decode()
SHOP = "https://example.com"

TOOLS = [
    cls
    for name, cls in sorted(vars(wc).items())
    if isinstance(cls, type) and issubclass(cls, Tool) and name.startswith("WooCommerce")
]
READERS = {
    "WooCommerceGetOrder",
    "WooCommerceGetProduct",
    "WooCommerceGetSalesReport",
    "WooCommerceGetStore",
    "WooCommerceListCoupons",
    "WooCommerceListCustomers",
    "WooCommerceListOrders",
    "WooCommerceListProductSales",
    "WooCommerceListProducts",
    "WooCommerceListReviews",
    "WooCommerceListTerms",
    "WooCommerceListVariations",
}

PRODUCT = {
    "id": 794,
    "name": "Premium Quality",
    "slug": "premium-quality-19",
    "permalink": f"{SHOP}/product/premium-quality-19/",
    "type": "simple",
    "status": "publish",
    "sku": "",
    "price": "21.99",
    "regular_price": "21.99",
    "sale_price": "",
    "manage_stock": False,
    "stock_quantity": None,
    "stock_status": "instock",
    "backorders": "no",
    "parent_id": 0,
    "categories": [{"id": 9, "name": "Clothing", "slug": "clothing"}],
    "images": [
        {"id": 42, "date_created": "2017-03-22T14:01:13", "src": f"{SHOP}/T_2_front-4.jpg", "name": "", "alt": ""}
    ],
    "attributes": [],
    "variations": [],
    "downloads": [{"id": "1", "file": f"{SHOP}/paid.zip"}],
    "meta_data": [{"id": 7, "key": "erp_id", "value": "A1"}],
    "_links": {"self": [{"href": f"{SHOP}/wp-json/wc/v3/products/794"}]},
}
VARIABLE = {
    "id": 22,
    "type": "variable",
    "parent_id": 0,
    "manage_stock": False,
    "stock_quantity": None,
    "variations": [23, 24],
    "attributes": [
        {"id": 6, "name": "Color", "variation": True, "options": ["Black", "Green"]},
        {"id": 0, "name": "Size", "variation": True, "options": ["S", "M"]},
        {"id": 0, "name": "Fabric", "variation": False, "options": ["Linen"]},
    ],
}
VARIATION = {
    "id": 732,
    "sku": "",
    "price": "9.00",
    "regular_price": "9.00",
    "sale_price": "",
    "status": "publish",
    "manage_stock": False,
    "stock_quantity": None,
    "stock_status": "instock",
    "image": {"id": 423, "src": f"{SHOP}/T_4_front-12.jpg", "name": "", "alt": ""},
    "attributes": [{"id": 6, "name": "Color", "option": "Black"}],
}
BILLING = {
    "first_name": "John",
    "last_name": "Doe",
    "address_1": "969 Market",
    "city": "San Francisco",
    "state": "CA",
    "postcode": "94103",
    "country": "US",
    "email": "john.doe@example.com",
    "phone": "(555) 555-5555",
}
ORDER = {
    "id": 727,
    "number": "727",
    "status": "processing",
    "currency": "USD",
    "total": "29.35",
    "total_tax": "1.35",
    "order_key": "wc_order_58d2d042d1d",
    "cart_hash": "hash",
    "customer_ip_address": "203.0.113.9",
    "customer_user_agent": "Browser",
    "customer_id": 0,
    "date_created": "2017-03-22T16:28:02",
    "date_paid": "2017-03-22T16:28:08",
    "payment_method": "bacs",
    "payment_method_title": "Direct Bank Transfer",
    "needs_payment": False,
    "is_editable": False,
    "payment_url": f"{SHOP}/checkout/order-pay/727/?pay_for_order=true&key=wc_order_58d2d042d1d",
    "billing": BILLING,
    "shipping": {"first_name": "John"},
    "meta_data": [{"id": 13106, "key": "_download_permissions_granted", "value": "yes"}],
    "line_items": [
        {
            "id": 315,
            "name": "Woo Single #1",
            "product_id": 93,
            "variation_id": 0,
            "quantity": 2,
            "subtotal": "6.00",
            "total": "6.00",
            "total_tax": "0.45",
            "taxes": [{"id": 75, "total": "0.45", "subtotal": "0.45"}],
            "meta_data": [],
            "price": 3,
        },
        {
            "id": 316,
            "name": "Ship Your Idea",
            "product_id": 22,
            "variation_id": 23,
            "quantity": 1,
            "subtotal": "12.00",
            "total": "12.00",
            "total_tax": "0.90",
            "taxes": [{"id": 75, "total": "0.9", "subtotal": "0.9"}],
            "meta_data": [
                {"id": 2095, "key": "pa_color", "value": "black"},
                {"id": 2096, "key": "_reduced_stock", "value": "1"},
            ],
            "price": 12,
        },
    ],
    "shipping_lines": [
        {
            "id": 317,
            "method_title": "Flat Rate",
            "method_id": "flat_rate",
            "total": "10.00",
            "total_tax": "0.00",
            "taxes": [],
        }
    ],
    "fee_lines": [],
    "coupon_lines": [],
    "refunds": [],
}
CUSTOMER = {
    "id": 25,
    "email": "john.doe@example.com",
    "first_name": "John",
    "last_name": "Doe",
    "role": "customer",
    "username": "john.doe",
    "billing": BILLING,
    "avatar_url": "https://secure.gravatar.com/avatar/8eb1",
}
NO_ROUTE = (404, "rest_no_route", "No route was found matching the URL and request method.")
UPDATES = {"mode": "immediate", "last_processed_date": None, "next_scheduled": None, "failed_count": 0}

Reply = httpx.Response | Exception


def ok(content: Any, *, status: int = 200, total: int | None = None, pages: int | None = None) -> httpx.Response:
    headers = {"X-WP-Total": str(total), "X-WP-TotalPages": str(pages)} if total is not None else {}
    return httpx.Response(status, json=content, headers=headers)


def refusal(status: int, code: str, message: str, **data: Any) -> httpx.Response:
    return httpx.Response(status, json={"code": code, "message": message, "data": {"status": status, **data}})


class Shop:
    """Answers the requests in order, and keeps them."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Reply] = []
        self.waits: list[float] = []

    def answers(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    @property
    def calls(self) -> list[str]:
        return [f"{request.method} {request.url.path.removeprefix('/wp-json/')}" for request in self.requests]

    def params(self, index: int = -1) -> dict[str, str]:
        params = dict(self.requests[index].url.params)
        params.pop("_fields", None)
        return params

    def fields(self, index: int = -1) -> list[str]:
        return self.requests[index].url.params["_fields"].split(",")

    def sent(self, index: int = -1) -> Any:
        return json.loads(self.requests[index].content)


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

    async def pause(seconds: float) -> None:
        simulated.waits.append(seconds)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(wc, "_pause", pause)
    return simulated


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WOOCOMMERCE_CONSUMER_KEY", KEY)
    monkeypatch.setenv("WOOCOMMERCE_CONSUMER_SECRET", SECRET)
    monkeypatch.setenv("WOOCOMMERCE_SHOP_URL", SHOP)


async def call(tool: Tool, **arguments: Any) -> Any:
    """Validate the arguments as a model's would be, and run the handler."""
    params = tool.params_model.model_validate(arguments)
    return await tool.handler(**{name: getattr(params, name) for name in type(params).model_fields})


def integration(monkeypatch: pytest.MonkeyPatch, **holds: str) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("woocommerce", "1")


# ---------------------------------------------------------------------------
# The set of tools
# ---------------------------------------------------------------------------


class TestTools:
    def test_exported(self) -> None:
        assert len(TOOLS) == 30
        for cls in TOOLS:
            assert cls.__name__ in timbal.tools.__all__
            assert getattr(timbal.tools, cls.__name__) is cls

    def test_only_the_readers_are_read_only(self) -> None:
        assert {cls.__name__ for cls in TOOLS if cls().read_only} == READERS

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_connection_is_not_an_argument(self, cls: type[Tool]) -> None:
        connection = {"consumer_key", "consumer_secret", "shop_url", "query_string_auth", "integration"}
        assert not connection & set(cls().params_model.model_fields)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_config_masks_the_key(self, cls: Any) -> None:
        tool = cls(consumer_key=KEY, consumer_secret=SECRET, shop_url=SHOP, query_string_auth=True)
        config = tool.get_config()
        for text in (json.dumps(config, default=str), repr(tool)):
            assert KEY not in text
            assert SECRET not in text
        assert "query_string_auth" in config


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class TestConnection:
    async def test_the_key_goes_in_the_authorization_header_only(self, shop: Shop) -> None:
        shop.answers(ok(PRODUCT))
        await call(wc.WooCommerceGetProduct(), product_id=794)
        [request] = shop.requests
        assert request.headers["authorization"] == f"Basic {BASIC}"
        assert str(request.url).startswith(f"{SHOP}/wp-json/wc/v3/products/794?_fields=id,")
        assert "target" not in request.extensions

    @pytest.mark.parametrize(
        ("shop_url", "address"),
        [
            ("https://example.com/", "https://example.com/wp-json/wc/v3/coupons"),
            ("example.com", "https://example.com/wp-json/wc/v3/coupons"),
            ("https://example.com/tienda/", "https://example.com/tienda/wp-json/wc/v3/coupons"),
            ("https://example.com/tienda/wp-json/wc/v3/", "https://example.com/tienda/wp-json/wc/v3/coupons"),
            ("https://example.com:8443", "https://example.com:8443/wp-json/wc/v3/coupons"),
        ],
    )
    async def test_address(self, shop: Shop, shop_url: str, address: str) -> None:
        shop.answers(ok([]))
        await call(wc.WooCommerceListCoupons(shop_url=shop_url))
        assert str(shop.requests[0].url).split("?")[0] == address

    @pytest.mark.parametrize(
        ("shop_url", "path"),
        [
            ("https://example.com/?rest_route=/", "/"),
            ("https://example.com/tienda/?rest_route=/", "/tienda/"),
            ("https://example.com/tienda/index.php?rest_route=%2F", "/tienda/"),
        ],
    )
    async def test_plain_permalinks(self, shop: Shop, shop_url: str, path: str) -> None:
        shop.answers(ok([]))
        await call(wc.WooCommerceListCoupons(shop_url=shop_url), code="SUMMER", limit=5)
        [request] = shop.requests
        assert request.url.path == path
        params = dict(request.url.params)
        assert params["rest_route"] == "/wc/v3/coupons"
        assert (params["code"], params["per_page"]) == ("SUMMER", "5")
        # Before 11.1 WooCommerce only reads the key if this is in the address, and not encoded.
        assert b"wp-json/wc/" in request.url.raw_path

    @pytest.mark.parametrize(
        "shop_url",
        [
            f"https://{KEY}:{SECRET}@example.com",
            f"https://example.com/?consumer_key={KEY}&consumer_secret={SECRET}",
            f"https://example.com/?rest_route=/&consumer_key={KEY}",
            f"https://example.com/#{SECRET}",
            f"ftp://example.com/{KEY}",
        ],
    )
    async def test_an_address_with_more_in_it_is_refused_without_repeating_it(self, shop: Shop, shop_url: str) -> None:
        with pytest.raises(ValueError, match="must be the address of the shop") as caught:
            await call(wc.WooCommerceListCoupons(shop_url=shop_url))
        assert KEY not in str(caught.value)
        assert SECRET not in str(caught.value)
        assert not shop.requests

    async def test_only_https(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="only work over HTTPS"):
            await call(wc.WooCommerceListCoupons(shop_url="http://example.com"))
        assert not shop.requests

    async def test_a_key_the_wrong_way_round(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="wrong way round") as caught:
            await call(wc.WooCommerceListCoupons(consumer_key=SECRET, consumer_secret=KEY))
        assert KEY not in str(caught.value)
        assert not shop.requests

    async def test_fields_win_over_the_integration(self, shop: Shop, monkeypatch: pytest.MonkeyPatch) -> None:
        shop.answers(ok([]))
        connection = integration(
            monkeypatch, consumer_key="ck_o", consumer_secret="cs_o", shop_url="https://other.example.com"
        )
        await call(
            wc.WooCommerceListCoupons(integration=connection, consumer_key=KEY, consumer_secret=SECRET, shop_url=SHOP)
        )
        assert shop.requests[0].headers["authorization"] == f"Basic {BASIC}"
        assert shop.requests[0].url.host == "example.com"

    async def test_integration(self, shop: Shop, monkeypatch: pytest.MonkeyPatch) -> None:
        shop.answers(ok([]))
        connection = integration(
            monkeypatch, consumer_key="ck_o", consumer_secret="cs_o", shop_url="https://other.example.com"
        )
        await call(wc.WooCommerceListCoupons(integration=connection))
        assert shop.requests[0].url.host == "other.example.com"
        assert shop.requests[0].headers["authorization"] == f"Basic {base64.b64encode(b'ck_o:cs_o').decode()}"

    async def test_the_environment_does_not_complete_an_integration(
        self, shop: Shop, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connection = integration(monkeypatch, consumer_key="ck_o", consumer_secret="cs_o")
        with pytest.raises(ValueError, match="shop_url") as caught:
            await call(wc.WooCommerceListCoupons(integration=connection))
        assert not isinstance(caught.value, CredentialNotAvailable)
        assert not shop.requests

    async def test_only_an_absent_connection_can_be_replaced_by_the_platform(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("WOOCOMMERCE_CONSUMER_KEY")
        monkeypatch.delenv("WOOCOMMERCE_CONSUMER_SECRET")
        with pytest.raises(ValueError, match="WOOCOMMERCE_CONSUMER_KEY") as caught:
            await call(wc.WooCommerceListCoupons())
        assert not isinstance(caught.value, CredentialNotAvailable)
        monkeypatch.delenv("WOOCOMMERCE_SHOP_URL")
        with pytest.raises(CredentialNotAvailable):
            await call(wc.WooCommerceListCoupons())


class TestKeyInTheAddress:
    @pytest.mark.parametrize("shop_url", [SHOP, f"{SHOP}/?rest_route=/"])
    async def test_it_is_sent_there_and_shown_nowhere(self, shop: Shop, shop_url: str) -> None:
        shop.answers(ok([]))
        await call(wc.WooCommerceListCoupons(query_string_auth=True, shop_url=shop_url), code="A&B")
        [request] = shop.requests
        assert "authorization" not in request.headers
        assert KEY not in str(request.url)
        path, _, query = request.extensions["target"].decode().partition("?")
        assert path == request.url.path
        assert dict(parse_qsl(query)) == {
            **dict(request.url.params),
            "consumer_key": KEY,
            "consumer_secret": SECRET,
        }

    async def test_without_other_parameters(self, shop: Shop) -> None:
        shop.answers(ok({**CUSTOMER, "id": 9}, status=201))
        await call(wc.WooCommerceCreateCustomer(query_string_auth=True), email="ana@example.com")
        target = shop.requests[0].extensions["target"].decode()
        assert target == f"/wp-json/wc/v3/customers?consumer_key={KEY}&consumer_secret={SECRET}"

    async def test_the_address_wordpress_repeats_is_not_logged(
        self, shop: Shop, caplog: pytest.LogCaptureFixture
    ) -> None:
        shop.answers(ok([]))
        await call(wc.WooCommerceListCoupons(query_string_auth=True))
        logger = logging.getLogger("httpcore.http11")
        with caplog.at_level(logging.DEBUG, logger="httpcore.http11"):
            logger.debug("Link: <%s?consumer_key=%s&consumer_secret=%s&page=2>; rel=next", SHOP, KEY, SECRET)
            logger.debug("send_request_body.started")
        assert KEY not in caplog.text
        assert SECRET not in caplog.text
        assert "page=2" in caplog.text
        assert "send_request_body.started" in caplog.text


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class TestLists:
    async def test_products(self, shop: Shop) -> None:
        shop.answers(ok([PRODUCT], total=41, pages=3))
        page = await call(
            wc.WooCommerceListProducts(),
            search="shirt",
            sku="A,B",
            status="publish",
            type="simple",
            category_id=9,
            tag_id=3,
            stock_status="instock",
            on_sale=False,
            featured=True,
            min_price=5,
            max_price=20.5,
            modified_from="2026-01-02",
            order_by="price",
            order="asc",
            limit=20,
            page=2,
        )
        assert shop.calls == ["GET wc/v3/products"]
        assert shop.params() == {
            "search": "shirt",
            "sku": "A,B",
            "status": "publish",
            "type": "simple",
            "category": "9",
            "tag": "3",
            "stock_status": "instock",
            "on_sale": "false",
            "featured": "true",
            "min_price": "5",
            "max_price": "20.5",
            "modified_after": "2026-01-01T23:59:59",
            "orderby": "price",
            "order": "asc",
            "per_page": "20",
            "page": "2",
        }
        assert {name: page[name] for name in ("count", "total", "page", "next_page")} == {
            "count": 1,
            "total": 41,
            "page": 2,
            "next_page": 3,
        }
        [product] = page["items"]
        assert product["categories"] == [{"id": 9, "name": "Clothing"}]
        assert not {"_links", "downloads", "meta_data", "images", "parent_id"} & set(product)

    async def test_nothing_optional_is_sent(self, shop: Shop) -> None:
        shop.answers(ok([], total=0, pages=0))
        page = await call(wc.WooCommerceListProducts())
        assert shop.params() == {
            "status": "any",
            "orderby": "date",
            "order": "desc",
            "per_page": "20",
            "page": "1",
        }
        assert page == {"items": [], "count": 0, "total": 0, "page": 1, "next_page": None}

    async def test_prices_the_wrong_way_round(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="min_price is higher"):
            await call(wc.WooCommerceListProducts(), min_price=5, max_price=4)
        assert not shop.requests

    async def test_pages_without_the_headers(self, shop: Shop) -> None:
        shop.answers(ok([PRODUCT, PRODUCT]), ok([PRODUCT]))
        page = await call(wc.WooCommerceListProducts(), limit=2)
        assert (page["total"], page["next_page"]) == (None, 2)
        page = await call(wc.WooCommerceListProducts(), limit=2, page=2)
        assert page["next_page"] is None

    async def test_past_the_last_page_there_is_no_total(self, shop: Shop) -> None:
        shop.answers(ok([], total=0, pages=0))
        assert (await call(wc.WooCommerceListOrders(), page=9))["total"] is None

    async def test_orders(self, shop: Shop) -> None:
        shop.answers(ok([ORDER], total=1, pages=1))
        page = await call(
            wc.WooCommerceListOrders(),
            status=["processing", "on-hold"],
            search="john",
            customer_id=25,
            product_id=93,
            created_from="2026-01-01",
            created_until="2026-01-31",
            modified_from="2026-01-05T10:00:00",
            order_by="modified",
        )
        # after and before leave out the moment itself, so each goes one second beyond.
        assert shop.params() == {
            "status": "processing,on-hold",
            "search": "john",
            "customer": "25",
            "product": "93",
            "after": "2025-12-31T23:59:59",
            "before": "2026-02-01T00:00:00",
            "modified_after": "2026-01-05T09:59:59",
            "orderby": "modified",
            "order": "desc",
            "per_page": "20",
            "page": "1",
        }
        assert page["items"] == [
            {
                "id": 727,
                "number": "727",
                "status": "processing",
                "currency": "USD",
                "total": "29.35",
                "date_created": "2017-03-22T16:28:02",
                "date_paid": "2017-03-22T16:28:08",
                "customer_id": 0,
                "payment_method_title": "Direct Bank Transfer",
                "customer_name": "John Doe",
                "customer_email": "john.doe@example.com",
                "units": 3,
            }
        ]

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"created_from": "2026-02-01", "created_until": "2026-01-01"}, "wrong way round"),
            ({"created_from": "01/02/2026"}, "is not a date"),
            ({"created_from": "2026-02-01T00:00:00+01:00"}, "own time zone"),
        ],
    )
    async def test_dates_refused(self, shop: Shop, arguments: dict[str, str], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(wc.WooCommerceListOrders(), **arguments)
        assert not shop.requests

    @pytest.mark.parametrize("status", ["processing,trash", "Processing", "a&b"])
    async def test_a_status_is_one_word(self, shop: Shop, status: str) -> None:
        with pytest.raises(ValueError):
            await call(wc.WooCommerceListOrders(), status=[status])
        assert not shop.requests

    async def test_customers(self, shop: Shop) -> None:
        shop.answers(ok([CUSTOMER], total=1, pages=1))
        page = await call(
            wc.WooCommerceListCustomers(),
            email="john.doe@example.com",
            search="john",
            customer_ids=[25, 26],
            role="all",
        )
        assert shop.params() == {
            "email": "john.doe@example.com",
            "search": "john",
            "include": "25,26",
            "role": "all",
            "orderby": "registered_date",
            "order": "desc",
            "per_page": "20",
            "page": "1",
        }
        assert not {"username", "avatar_url"} & set(page["items"][0])

    async def test_coupons(self, shop: Shop) -> None:
        shop.answers(ok([{"id": 719, "code": "10off", "amount": "10.00", "used_by": ["25"]}], total=1, pages=1))
        page = await call(wc.WooCommerceListCoupons(), code="10OFF")
        assert shop.params() == {"code": "10OFF", "per_page": "20", "page": "1"}
        assert page["items"] == [{"id": 719, "code": "10off", "amount": "10.00"}]

    async def test_reviews(self, shop: Shop) -> None:
        review = {"id": 22, "product_id": 22, "status": "approved", "rating": 5, "reviewer_avatar_urls": {"24": "x"}}
        shop.answers(ok([review], total=1, pages=1))
        page = await call(wc.WooCommerceListReviews(), product_id=22, status="hold", created_until="2026-01-31")
        assert shop.params() == {
            "status": "hold",
            "product": "22",
            "before": "2026-02-01T00:00:00",
            "per_page": "20",
            "page": "1",
        }
        assert "reviewer_avatar_urls" not in page["items"][0]

    async def test_something_that_is_not_a_list(self, shop: Shop) -> None:
        shop.answers(ok({"id": 1}))
        with pytest.raises(WooCommerceError, match="not a list"):
            await call(wc.WooCommerceListCoupons())


class TestTerms:
    @pytest.mark.parametrize(
        ("kind", "arguments", "route"),
        [
            ("category", {}, "products/categories"),
            ("tag", {}, "products/tags"),
            ("brand", {}, "products/brands"),
            ("shipping_class", {}, "products/shipping_classes"),
            ("attribute", {}, "products/attributes"),
            ("attribute_value", {"attribute_id": 6}, "products/attributes/6/terms"),
        ],
    )
    async def test_routes(self, shop: Shop, kind: str, arguments: dict[str, int], route: str) -> None:
        shop.answers(ok([{"id": 9, "name": "Clothing", "_links": {}}]), ok({"id": 10}), ok({"id": 9}))
        page = await call(wc.WooCommerceListTerms(), kind=kind, **arguments)
        assert page["items"] == [{"id": 9, "name": "Clothing"}]
        await call(wc.WooCommerceCreateTerm(), kind=kind, name="New", **arguments)
        await call(wc.WooCommerceUpdateTerm(), kind=kind, term_id=9, name="Other", **arguments)
        assert shop.calls == [f"GET wc/v3/{route}", f"POST wc/v3/{route}", f"PUT wc/v3/{route}/9"]

    async def test_filters(self, shop: Shop) -> None:
        shop.answers(ok([], total=0, pages=0))
        await call(wc.WooCommerceListTerms(), kind="category", search="shirt", parent_id=0)
        assert shop.params() == {
            "search": "shirt",
            "parent": "0",
            "orderby": "name",
            "order": "asc",
            "per_page": "20",
            "page": "1",
        }

    async def test_attributes_come_all_at_once(self, shop: Shop) -> None:
        shop.answers(*[ok([{"id": i, "name": str(i)} for i in range(1, 6)], total=5, pages=1)] * 2)
        first = await call(wc.WooCommerceListTerms(), kind="attribute", limit=2)
        assert ([term["id"] for term in first["items"]], first["total"], first["next_page"]) == ([1, 2], 5, 2)
        last = await call(wc.WooCommerceListTerms(), kind="attribute", limit=2, page=3)
        assert ([term["id"] for term in last["items"]], last["next_page"]) == ([5], None)

    @pytest.mark.parametrize(
        ("tool", "arguments", "message"),
        [
            (wc.WooCommerceListTerms, {"kind": "attribute_value"}, "attribute_id goes with"),
            (wc.WooCommerceListTerms, {"kind": "tag", "attribute_id": 6}, "attribute_id goes with"),
            (wc.WooCommerceListTerms, {"kind": "tag", "parent_id": 6}, "under another one"),
            (wc.WooCommerceListTerms, {"kind": "attribute", "search": "x"}, "cannot search attributes"),
            (wc.WooCommerceCreateTerm, {"kind": "tag", "name": "x", "parent_id": 6}, "under another one"),
            (wc.WooCommerceCreateTerm, {"kind": "attribute", "name": "x", "description": "y"}, "no description"),
            (wc.WooCommerceUpdateTerm, {"kind": "category", "term_id": 6, "parent_id": 6}, "under itself"),
            (wc.WooCommerceUpdateTerm, {"kind": "category", "term_id": 6}, "Nothing to change"),
        ],
    )
    async def test_refused(self, shop: Shop, tool: Any, arguments: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(tool(), **arguments)
        assert not shop.requests

    async def test_create(self, shop: Shop) -> None:
        shop.answers(ok({"id": 10, "name": "Mugs", "parent": 9}, status=201))
        await call(
            wc.WooCommerceCreateTerm(), kind="category", name="Mugs", parent_id=9, description="All", slug="mugs"
        )
        assert shop.sent() == {"name": "Mugs", "parent": 9, "description": "All", "slug": "mugs"}

    async def test_to_the_top(self, shop: Shop) -> None:
        shop.answers(ok({"id": 10, "parent": 0}))
        await call(wc.WooCommerceUpdateTerm(), kind="category", term_id=10, parent_id=0)
        assert shop.sent() == {"parent": 0}

    async def test_one_that_exists_gives_its_id(self, shop: Shop) -> None:
        shop.answers(refusal(400, "term_exists", "A term with the name provided already exists.", resource_id=16))
        with pytest.raises(WooCommerceError, match=r"already exists \(id 16\)"):
            await call(wc.WooCommerceCreateTerm(), kind="category", name="Mugs")


class TestProduct:
    async def test_get(self, shop: Shop) -> None:
        shop.answers(ok(PRODUCT))
        product = await call(wc.WooCommerceGetProduct(), product_id=794)
        assert shop.calls == ["GET wc/v3/products/794"]
        assert not {"downloads", "meta_data"} & set(shop.fields())
        assert not {"downloads", "meta_data", "custom_fields", "_links"} & set(product)
        assert product["images"] == [{"id": 42, "src": f"{SHOP}/T_2_front-4.jpg", "name": "", "alt": ""}]

    async def test_custom_fields_only_when_asked(self, shop: Shop) -> None:
        shop.answers(ok(PRODUCT))
        product = await call(wc.WooCommerceGetProduct(), product_id=794, include_custom_fields=True)
        assert "meta_data" in shop.fields()
        assert product["custom_fields"] == [{"key": "erp_id", "value": "A1"}]

    async def test_variations(self, shop: Shop) -> None:
        shop.answers(ok(VARIABLE), ok([VARIATION], total=1, pages=1))
        page = await call(wc.WooCommerceListVariations(), product_id=22, stock_status="instock")
        assert shop.calls == ["GET wc/v3/products/22", "GET wc/v3/products/22/variations"]
        assert shop.params() == {
            "stock_status": "instock",
            "orderby": "id",
            "order": "asc",
            "per_page": "20",
            "page": "1",
        }
        assert page["items"][0]["image"] == {"id": 423, "src": f"{SHOP}/T_4_front-12.jpg"}

    @pytest.mark.parametrize(
        ("product", "message"),
        [
            (PRODUCT, "is of type 'simple'"),
            ({"id": 23, "type": "variation", "parent_id": 22}, "It is a variation of product 22"),
        ],
    )
    async def test_variations_of_something_else(self, shop: Shop, product: dict[str, Any], message: str) -> None:
        shop.answers(ok(product))
        with pytest.raises(ValueError, match=message):
            await call(wc.WooCommerceListVariations(), product_id=product["id"])


class TestOrder:
    async def test_get(self, shop: Shop) -> None:
        shop.answers(ok(ORDER))
        order = await call(wc.WooCommerceGetOrder(), order_id=727)
        assert shop.calls == ["GET wc/v3/orders/727"]
        private = {"order_key", "cart_hash", "customer_ip_address", "customer_user_agent", "payment_url", "meta_data"}
        assert not private & set(shop.fields())
        # A shop that ignores _fields sends them all the same.
        assert not private & set(order)
        assert "wc_order_58d2d042d1d" not in json.dumps(order)
        assert order["line_items"][1]["options"] == {"pa_color": "black"}
        assert "options" not in order["line_items"][0]

    async def test_everything_else(self, shop: Shop) -> None:
        note = {"id": 281, "author": "system", "note": "Order ok!!!", "customer_note": False, "_links": {}}
        refund = {"id": 726, "amount": "10.00", "refunded_payment": False, "refunded_by": 1, "line_items": []}
        shop.answers(ok({**ORDER, "needs_payment": True}), ok([note]), ok([refund]))
        order = await call(
            wc.WooCommerceGetOrder(),
            order_id=727,
            include=["notes", "refunds", "custom_fields", "payment_link"],
        )
        assert shop.calls == ["GET wc/v3/orders/727", "GET wc/v3/orders/727/notes", "GET wc/v3/orders/727/refunds"]
        assert order["notes"] == [{"id": 281, "author": "system", "note": "Order ok!!!", "customer_note": False}]
        assert order["refunds"][0]["amount"] == "10.00"
        assert order["custom_fields"] == [{"key": "_download_permissions_granted", "value": "yes"}]
        assert order["payment_link"] == ORDER["payment_url"]

    async def test_a_paid_order_has_no_payment_link(self, shop: Shop) -> None:
        shop.answers(ok(ORDER))
        order = await call(wc.WooCommerceGetOrder(), order_id=727, include=["payment_link"])
        assert order["payment_link"] is None


class TestStore:
    SETTINGS = {
        "general": {"default_country": "US:CA", "currency": "USD", "calc_taxes": "yes", "price_num_decimals": "2"},
        "products": {"manage_stock": "yes", "weight_unit": "kg", "dimension_unit": "cm"},
        "tax": {"prices_include_tax": "no"},
    }

    def general(self) -> list[httpx.Response]:
        groups = [
            ok([{"id": f"woocommerce_{name}", "value": value} for name, value in group.items()])
            for group in self.SETTINGS.values()
        ]
        site = {"name": "Shop", "url": SHOP, "timezone_string": "", "gmt_offset": 5.5}
        return [ok(site), ok({"environment": {"version": "11.4.1"}}), *groups]

    async def test_general(self, shop: Shop) -> None:
        shop.answers(*self.general())
        store = await call(wc.WooCommerceGetStore())
        assert shop.calls == [
            "GET ",
            "GET wc/v3/system_status",
            "GET wc/v3/settings/general",
            "GET wc/v3/settings/products",
            "GET wc/v3/settings/tax",
        ]
        # The whole report makes the shop call other servers.
        assert shop.fields(1) == ["environment.version"]
        assert (store["woocommerce_version"], store["currency"], store["timezone"]) == ("11.4.1", "USD", "UTC+5.5")
        assert (store["address"]["country"], store["address"]["state"]) == ("US", "CA")
        assert (store["taxes_enabled"], store["prices_include_tax"], store["coupons_enabled"]) == (True, False, False)

    async def test_the_site_of_a_shop_with_plain_permalinks(self, shop: Shop) -> None:
        shop.answers(*self.general())
        await call(wc.WooCommerceGetStore(shop_url=f"{SHOP}/?rest_route=/"))
        assert shop.requests[0].url.params["rest_route"] == "/"

    async def test_payment_methods_do_not_show_their_settings(self, shop: Shop) -> None:
        gateway = {
            "id": "stripe",
            "title": "Card",
            "enabled": True,
            "method_title": "Stripe",
            "method_supports": ["products", "refunds"],
            "settings": {"secret_key": {"id": "secret_key", "value": "sk_live_madeup"}},
        }
        shop.answers(*self.general(), ok([gateway]))
        store = await call(wc.WooCommerceGetStore(), include=["payment_methods"])
        assert "settings" not in shop.fields()
        assert store["payment_methods"] == [
            {"id": "stripe", "title": "Card", "enabled": True, "method_title": "Stripe", "can_refund": True}
        ]
        assert "sk_live_madeup" not in json.dumps(store)

    async def test_shipping(self, shop: Shop) -> None:
        flat = {
            "instance_id": 26,
            "title": "Flat rate",
            "enabled": True,
            "method_id": "flat_rate",
            "settings": {
                "title": {"value": "Flat rate"},
                "cost": {"value": "10.00"},
                "class_cost_92": {"value": "5"},
            },
        }
        courier = {
            "instance_id": 27,
            "title": "Courier",
            "enabled": True,
            "method_id": "courier",
            "settings": {"cost": {"value": "madeup-token"}, "api_key": {"value": "madeup-token"}},
        }
        shop.answers(
            *self.general(),
            ok([{"id": 5, "name": "US"}]),
            ok([{"code": "US", "type": "country", "_links": {}}]),
            ok([flat, courier]),
        )
        store = await call(wc.WooCommerceGetStore(), include=["shipping"])
        assert shop.calls[-2:] == ["GET wc/v3/shipping/zones/5/locations", "GET wc/v3/shipping/zones/5/methods"]
        [zone] = store["shipping"]["zones"]
        assert zone["locations"] == [{"type": "country", "code": "US"}]
        assert zone["methods"][0]["settings"] == {"cost": "10.00", "class_cost_92": "5"}
        assert "settings" not in zone["methods"][1]
        assert "madeup-token" not in json.dumps(store)

    async def test_taxes(self, shop: Shop) -> None:
        rate = {"id": 72, "country": "US", "state": "AL", "rate": "4.0000", "class": "standard", "_links": {}}
        shop.answers(*self.general(), ok([{"slug": "standard", "name": "Standard"}]), ok([rate], total=300, pages=3))
        store = await call(wc.WooCommerceGetStore(), include=["taxes"])
        assert store["taxes"]["total"] == 300
        assert "_links" not in store["taxes"]["rates"][0]


class TestReports:
    STATS = {
        "totals": {
            "orders_count": 2,
            "net_revenue": 5.329070518200751e-15,
            "taxes": 6.3000000000000001,
            "segments": [],
        },
        "intervals": [
            {
                "interval": "2026-01",
                "date_start": "2026-01-01 00:00:00",
                "date_end": "2026-01-31 23:59:59",
                "subtotals": {"orders_count": 2, "segments": []},
            }
        ],
    }

    async def test_sales(self, shop: Shop) -> None:
        shop.answers(ok(self.STATS, total=1, pages=1), ok(UPDATES))
        report = await call(wc.WooCommerceGetSalesReport(), from_date="2026-01-01", to_date="2026-01-31")
        assert shop.calls == ["GET wc-analytics/reports/revenue/stats", "GET wc-analytics/imports/status"]
        assert shop.params(0) == {
            "after": "2026-01-01T00:00:00",
            "before": "2026-01-31T23:59:59",
            "interval": "month",
            "orderby": "date",
            "order": "asc",
            "per_page": "31",
            "page": "1",
        }
        assert report["totals"] == {"orders_count": 2, "net_revenue": 0.0, "taxes": 6.3}
        assert report["intervals"]["items"] == [
            {"from": "2026-01-01 00:00:00", "to": "2026-01-31 23:59:59", "orders_count": 2}
        ]
        assert report["updates"] == {"mode": "immediate"}

    async def test_products(self, shop: Shop) -> None:
        row = {
            "product_id": 93,
            "items_sold": 4,
            "net_revenue": 40.00000000000001,
            "orders_count": 3,
            "extended_info": {"name": "Woo Single #1", "sku": "WS1", "image": "<img>"},
        }
        shop.answers(ok([row], total=1, pages=1), ok(UPDATES))
        page = await call(
            wc.WooCommerceListProductSales(), from_date="2026-01-01", to_date="2026-01-31", order_by="net_revenue"
        )
        assert shop.calls[0] == "GET wc-analytics/reports/products"
        assert shop.params(0)["extended_info"] == "true"
        assert shop.params(0)["orderby"] == "net_revenue"
        assert page["items"] == [
            {
                "product_id": 93,
                "name": "Woo Single #1",
                "sku": "WS1",
                "items_sold": 4,
                "net_revenue": 40.0,
                "orders_count": 3,
            }
        ]

    @pytest.mark.parametrize(
        ("reply", "updates"),
        [
            (
                ok({**UPDATES, "mode": "scheduled", "last_processed_date": "2026-01-31 06:00:00"}),
                {"mode": "scheduled", "last_processed_date": "2026-01-31 06:00:00", "next_scheduled": None},
            ),
            (refusal(*NO_ROUTE), {"mode": "immediate"}),
            (refusal(403, "woocommerce_rest_cannot_view", "Sorry."), {"mode": "unknown"}),
        ],
        ids=["in batches", "before there were batches", "not allowed"],
    )
    async def test_until_when(self, shop: Shop, reply: httpx.Response, updates: dict[str, Any]) -> None:
        shop.answers(ok(self.STATS, total=1, pages=1), reply)
        report = await call(wc.WooCommerceGetSalesReport(), from_date="2026-01-01", to_date="2026-01-31")
        assert report["updates"] == updates

    async def test_analytics_turned_off(self, shop: Shop) -> None:
        shop.answers(refusal(*NO_ROUTE))
        with pytest.raises(WooCommerceError, match="Analytics is turned off"):
            await call(wc.WooCommerceGetSalesReport(), from_date="2026-01-01", to_date="2026-01-31")


# ---------------------------------------------------------------------------
# Writing the catalog
# ---------------------------------------------------------------------------


class TestCreateProduct:
    async def test_everything(self, shop: Shop) -> None:
        saved = {
            **PRODUCT,
            "regular_price": "20",
            "sale_price": "15.5",
            "date_on_sale_from": "2026-01-01T00:00:00",
            "date_on_sale_to": "2026-01-31T23:59:59",
            "global_unique_id": "8412345678905",
            "manage_stock": True,
            "stock_quantity": 3,
            "tags": [{"id": 3}],
            "brands": [{"id": 4}],
            "attributes": [{"id": 6}, {"id": 0, "name": "Size"}],
            "tax_class": "",
            "shipping_class": "bulky",
        }
        shop.answers(ok(saved, status=201))
        product = await call(
            wc.WooCommerceCreateProduct(),
            name="Mug",
            regular_price=20.0,
            sale_price=15.5,
            sale_from="2026-01-01",
            sale_until="2026-01-31",
            description="<p>Long</p>",
            short_description="Short",
            sku="M1",
            barcode="8412345678905",
            stock_quantity=3,
            category_ids=[9],
            tag_ids=[3],
            brand_ids=[4],
            images=[{"id": 42}, {"src": "https://example.org/a.png", "alt": "Front"}],
            attributes=[{"id": 6, "options": ["Black"]}, {"name": "Size", "options": ["M"], "visible": False}],
            weight=0.00003,
            length=10,
            tax_class="standard",
            shipping_class="bulky",
            custom_fields={"erp_id": "A1", "old": None},
        )
        assert shop.calls == ["POST wc/v3/products"]
        assert shop.sent() == {
            "name": "Mug",
            "type": "simple",
            "status": "draft",
            "regular_price": "20",
            "sale_price": "15.5",
            "date_on_sale_from": "2026-01-01T00:00:00",
            "date_on_sale_to": "2026-01-31T23:59:59",
            "description": "<p>Long</p>",
            "short_description": "Short",
            "sku": "M1",
            "global_unique_id": "8412345678905",
            "manage_stock": True,
            "stock_quantity": 3,
            "categories": [{"id": 9}],
            "tags": [{"id": 3}],
            "brands": [{"id": 4}],
            "images": [{"id": 42}, {"src": "https://example.org/a.png", "alt": "Front"}],
            "attributes": [
                {"id": 6, "options": ["Black"], "variation": False, "visible": True},
                {"name": "Size", "options": ["M"], "variation": False, "visible": False},
            ],
            "weight": "0.00003",
            "dimensions": {"length": "10"},
            "tax_class": "",
            "shipping_class": "bulky",
            "meta_data": [{"key": "erp_id", "value": "A1"}, {"key": "old", "value": None}],
        }
        assert "not_saved" not in product

    async def test_only_a_name(self, shop: Shop) -> None:
        shop.answers(ok(PRODUCT, status=201))
        await call(wc.WooCommerceCreateProduct(), name="Mug")
        assert shop.sent() == {"name": "Mug", "type": "simple", "status": "draft"}

    async def test_what_the_shop_drops_is_told(self, shop: Shop) -> None:
        saved = {**PRODUCT, "manage_stock": False, "stock_quantity": None, "shipping_class": "", "sale_price": ""}
        saved.pop("global_unique_id", None)
        shop.answers(ok(saved, status=201))
        product = await call(
            wc.WooCommerceCreateProduct(),
            name="Mug",
            regular_price=21.99,
            sale_price=5,
            category_ids=[9, 99],
            shipping_class="nope",
            stock_quantity=3,
            barcode="8412345678905",
        )
        assert product["not_saved"] == [
            "sale_price",
            "global_unique_id",
            "manage_stock",
            "stock_quantity",
            "categories: 99",
            "shipping_class",
        ]

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"type": "variable", "regular_price": 5}, "prices of its variations"),
            ({"type": "grouped", "sale_price": 5}, "prices of the products it groups"),
            ({"type": "external", "stock_quantity": 5}, "keeps no stock of external"),
            ({"external_url": "https://example.org"}, "only for type 'external'"),
            ({"grouped_product_ids": [1]}, "only for type 'grouped'"),
            ({"regular_price": 5, "sale_price": 5}, "lower than regular_price"),
            ({"images": [{"id": 1, "src": "https://example.org/a.png"}]}, "either id or src"),
            ({"images": [{"alt": "x"}]}, "either id or src"),
            ({"attributes": [{"options": ["x"]}]}, "either id or name"),
            ({"images": [{"src": "file:///etc/passwd"}]}, "pattern"),
            ({"regular_price": -1}, "greater than or equal"),
            ({"regular_price": float("inf")}, "finite"),
        ],
    )
    async def test_refused(self, shop: Shop, arguments: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(wc.WooCommerceCreateProduct(), name="Mug", **arguments)
        assert not shop.requests


class TestUpdateProduct:
    async def test_sends_only_what_changes(self, shop: Shop) -> None:
        shop.answers(ok({**PRODUCT, "featured": False}))
        await call(wc.WooCommerceUpdateProduct(), product_id=794, featured=False, description="")
        assert shop.calls == ["PUT wc/v3/products/794"]
        assert shop.sent() == {"featured": False, "description": ""}

    async def test_lists_are_sent_whole_even_when_empty(self, shop: Shop) -> None:
        shop.answers(ok({**PRODUCT, "images": [], "categories": []}))
        await call(wc.WooCommerceUpdateProduct(), product_id=794, images=[], upsell_ids=[])
        assert shop.sent() == {"images": [], "upsell_ids": []}

    async def test_end_of_a_sale(self, shop: Shop) -> None:
        shop.answers(ok({**PRODUCT, "date_on_sale_from": None, "date_on_sale_to": None}))
        product = await call(wc.WooCommerceUpdateProduct(), product_id=794, end_sale=True)
        assert shop.sent() == {"sale_price": "", "date_on_sale_from": "", "date_on_sale_to": ""}
        assert "not_saved" not in product

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({}, "Nothing to change"),
            ({"end_sale": True, "sale_price": 3}, "end_sale takes the sale price"),
            ({"sale_price": 3, "sale_from": "2026-02-01", "sale_until": "2026-01-01"}, "wrong way round"),
        ],
    )
    async def test_refused(self, shop: Shop, arguments: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(wc.WooCommerceUpdateProduct(), product_id=794, **arguments)
        assert not shop.requests

    async def test_a_variation_is_told_apart(self, shop: Shop) -> None:
        message = "To manipulate product variations you should use the /products/&lt;product_id&gt;/variations/&lt;id&gt; endpoint."
        shop.answers(refusal(404, "woocommerce_rest_invalid_product_id", message))
        with pytest.raises(WooCommerceError, match="is a variation, not a product"):
            await call(wc.WooCommerceUpdateProduct(), product_id=23, name="x")


class TestVariations:
    async def test_create(self, shop: Shop) -> None:
        chosen = [{"id": 6, "name": "Color", "option": "Black"}, {"id": 0, "name": "Size", "option": "M"}]
        saved = {**VARIATION, "manage_stock": True, "stock_quantity": 4, "status": "private", "attributes": chosen}
        shop.answers(ok(VARIABLE), ok(saved, status=201))
        variation = await call(
            wc.WooCommerceCreateVariation(),
            product_id=22,
            options=[{"attribute": "color", "value": "BLACK"}, {"attribute": "Size", "value": "m"}],
            regular_price=9,
            stock_quantity=4,
            enabled=False,
        )
        assert shop.calls == ["GET wc/v3/products/22", "POST wc/v3/products/22/variations"]
        assert shop.sent() == {
            "attributes": [{"id": 6, "option": "Black"}, {"name": "Size", "option": "M"}],
            "regular_price": "9",
            "manage_stock": True,
            "stock_quantity": 4,
            "status": "private",
        }
        assert (variation["product_id"], variation["id"]) == (22, 732)
        assert "not_saved" not in variation

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ([{"attribute": "Color", "value": "Pink"}], "'Pink' is not a value of Color.*Black, Green"),
            ([{"attribute": "Fabric", "value": "Linen"}], "no attribute 'Fabric' for variations.*Color, Size"),
            ([{"attribute": "Color", "value": "Black"}, {"attribute": "color", "value": "Green"}], "twice"),
        ],
    )
    async def test_options_woocommerce_would_ignore(
        self, shop: Shop, options: list[dict[str, str]], message: str
    ) -> None:
        shop.answers(ok(VARIABLE))
        with pytest.raises(ValueError, match=message):
            await call(wc.WooCommerceCreateVariation(), product_id=22, options=options, regular_price=9)
        assert shop.calls == ["GET wc/v3/products/22"]

    async def test_under_a_product_that_has_none(self, shop: Shop) -> None:
        shop.answers(ok(PRODUCT))
        with pytest.raises(ValueError, match="only 'variable' products have variations"):
            await call(
                wc.WooCommerceCreateVariation(),
                product_id=794,
                options=[{"attribute": "Color", "value": "Black"}],
                regular_price=9,
            )
        assert len(shop.requests) == 1

    async def test_update(self, shop: Shop) -> None:
        shop.answers(ok({**VARIATION, "regular_price": "10"}))
        await call(
            wc.WooCommerceUpdateVariation(),
            product_id=22,
            variation_id=732,
            regular_price=10,
            enabled=True,
            image={"id": 5},
        )
        assert shop.calls == ["PUT wc/v3/products/22/variations/732"]
        assert shop.sent() == {"regular_price": "10", "image": {"id": 5}, "status": "publish"}

    async def test_nothing_to_change(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="Nothing to change"):
            await call(wc.WooCommerceUpdateVariation(), product_id=22, variation_id=732)
        assert not shop.requests


COUNTED = {**PRODUCT, "manage_stock": True, "stock_quantity": 10}


class TestStock:
    async def test_quantity(self, shop: Shop) -> None:
        shop.answers(ok(PRODUCT), ok({**COUNTED, "stock_quantity": 7}))
        stock = await call(wc.WooCommerceUpdateStock(), product_id=794, quantity=7)
        assert shop.calls == ["GET wc/v3/products/794", "PUT wc/v3/products/794"]
        assert shop.sent() == {"manage_stock": True, "stock_quantity": 7}
        assert stock == {
            "product_id": 794,
            "previous": {"stock_quantity": None, "stock_status": "instock"},
            "stock_quantity": 7,
            "stock_status": "instock",
        }

    async def test_change_is_added_by_the_shop(self, shop: Shop) -> None:
        shop.answers(ok(COUNTED), ok({**COUNTED, "stock_quantity": 6}))
        await call(wc.WooCommerceUpdateStock(), product_id=794, change=-4)
        assert shop.sent() == {"inventory_delta": -4}

    async def test_variation(self, shop: Shop) -> None:
        counted = {**VARIATION, "manage_stock": True, "stock_quantity": 2}
        shop.answers(ok(VARIABLE), ok(counted), ok({**counted, "stock_quantity": 5}))
        stock = await call(wc.WooCommerceUpdateStock(), product_id=22, variation_id=732, quantity=5)
        assert shop.calls[1:] == ["GET wc/v3/products/22/variations/732", "PUT wc/v3/products/22/variations/732"]
        assert (stock["variation_id"], stock["previous"]["stock_quantity"], stock["stock_quantity"]) == (732, 2, 5)

    async def test_status(self, shop: Shop) -> None:
        shop.answers(ok(PRODUCT), ok({**PRODUCT, "stock_status": "outofstock"}))
        stock = await call(wc.WooCommerceUpdateStock(), product_id=794, stock_status="outofstock")
        assert shop.sent() == {"stock_status": "outofstock"}
        assert stock["stock_status"] == "outofstock"
        assert "not_saved" not in stock

    async def test_a_status_the_shop_does_not_keep(self, shop: Shop) -> None:
        shop.answers(ok(PRODUCT), ok(PRODUCT))
        stock = await call(wc.WooCommerceUpdateStock(), product_id=794, stock_status="outofstock")
        assert stock["not_saved"] == ["stock_status"]

    async def test_a_shop_that_keeps_no_stock(self, shop: Shop) -> None:
        shop.answers(ok(PRODUCT), ok(PRODUCT))
        with pytest.raises(WooCommerceError, match="stock management is turned off"):
            await call(wc.WooCommerceUpdateStock(), product_id=794, quantity=7)

    @pytest.mark.parametrize(
        ("replies", "arguments", "message"),
        [
            ([VARIABLE], {"quantity": 1}, "Give variation_id, one of: 23, 24"),
            ([{"type": "variation", "parent_id": 22}], {"quantity": 1}, "with product_id 22"),
            ([{"type": "external"}], {"quantity": 1}, "keeps no stock of external"),
            ([VARIABLE, {"manage_stock": "parent"}], {"quantity": 1, "variation_id": 23}, "shares the stock"),
            ([COUNTED], {"stock_status": "outofstock"}, "counts the units"),
            ([PRODUCT], {"change": 1}, "does not count the units"),
            ([COUNTED], {"change": -11}, "only 10 units"),
        ],
    )
    async def test_refused_after_reading(
        self, shop: Shop, replies: list[dict[str, Any]], arguments: dict[str, Any], message: str
    ) -> None:
        shop.answers(*(ok(reply) for reply in replies))
        with pytest.raises(ValueError, match=message):
            await call(wc.WooCommerceUpdateStock(), product_id=1, **arguments)
        assert {request.method for request in shop.requests} == {"GET"}

    async def test_backorders_go_below_zero(self, shop: Shop) -> None:
        shop.answers(ok({**COUNTED, "backorders": "notify"}), ok({**COUNTED, "stock_quantity": -1}))
        assert (await call(wc.WooCommerceUpdateStock(), product_id=794, change=-11))["stock_quantity"] == -1

    async def test_the_stock_variations_share(self, shop: Shop) -> None:
        shared = {**VARIABLE, "manage_stock": True, "stock_quantity": 5, "backorders": "no"}
        shop.answers(ok(shared), ok({**shared, "stock_quantity": 6}))
        assert (await call(wc.WooCommerceUpdateStock(), product_id=22, change=1))["stock_quantity"] == 6

    @pytest.mark.parametrize("arguments", [{}, {"quantity": 1, "change": 1}, {"change": 0}])
    async def test_one_way_at_a_time(self, shop: Shop, arguments: dict[str, int]) -> None:
        with pytest.raises(ValueError, match="Give one of"):
            await call(wc.WooCommerceUpdateStock(), product_id=794, **arguments)
        assert not shop.requests


# ---------------------------------------------------------------------------
# Writing orders
# ---------------------------------------------------------------------------


class TestCreateOrder:
    async def test_everything(self, shop: Shop) -> None:
        shop.answers(ok([PRODUCT, VARIABLE]), ok([{"id": 719}]), ok(ORDER, status=201))
        order = await call(
            wc.WooCommerceCreateOrder(),
            items=[
                {"product_id": 794, "quantity": 3, "unit_price": 3.35},
                {"product_id": 22, "variation_id": 23},
            ],
            customer_id=25,
            billing={"first_name": "John", "country": "US", "email": "john.doe@example.com"},
            shipping={"city": "San Francisco"},
            shipping_lines=[{"title": "Flat Rate", "total": 10}],
            fees=[{"name": "Gift", "total": -2}],
            coupon_codes=["10off"],
            status="processing",
            mark_as_paid=True,
            payment_method="bacs",
            payment_method_title="Direct Bank Transfer",
            customer_note="Ring twice",
            custom_fields={"channel": "phone"},
        )
        assert shop.calls == ["GET wc/v3/products", "GET wc/v3/coupons", "POST wc/v3/orders"]
        assert shop.params(0) == {"include": "22,794", "per_page": "100"}
        assert shop.sent() == {
            "status": "processing",
            "set_paid": True,
            "customer_id": 25,
            "billing": {"first_name": "John", "country": "US", "email": "john.doe@example.com"},
            "shipping": {"city": "San Francisco"},
            "line_items": [
                {"product_id": 794, "quantity": 3, "subtotal": "10.05", "total": "10.05"},
                {"product_id": 22, "variation_id": 23, "quantity": 1},
            ],
            "shipping_lines": [{"method_id": "flat_rate", "method_title": "Flat Rate", "total": "10"}],
            "fee_lines": [{"name": "Gift", "total": "-2"}],
            "coupon_lines": [{"code": "10off"}],
            "payment_method": "bacs",
            "payment_method_title": "Direct Bank Transfer",
            "customer_note": "Ring twice",
            "meta_data": [{"key": "channel", "value": "phone"}],
        }
        assert "order_key" not in order

    async def test_by_default_it_is_unpaid(self, shop: Shop) -> None:
        shop.answers(ok([PRODUCT]), ok(ORDER, status=201))
        await call(wc.WooCommerceCreateOrder(), items=[{"product_id": 794}])
        assert shop.sent() == {"status": "pending", "line_items": [{"product_id": 794, "quantity": 1}]}

    @pytest.mark.parametrize(
        ("item", "message"),
        [
            ({"product_id": 5}, "has no product 5"),
            ({"product_id": 22}, "Give variation_id, one of: 23, 24"),
            ({"product_id": 22, "variation_id": 99}, "has no variation 99"),
            ({"product_id": 794, "variation_id": 23}, "has no variation 23"),
        ],
    )
    async def test_products_woocommerce_would_take_wrong(self, shop: Shop, item: dict[str, int], message: str) -> None:
        shop.answers(ok([PRODUCT, VARIABLE]))
        with pytest.raises(ValueError, match=message):
            await call(wc.WooCommerceCreateOrder(), items=[item])
        assert shop.calls == ["GET wc/v3/products"]

    async def test_an_unknown_coupon_is_not_sent(self, shop: Shop) -> None:
        shop.answers(ok([PRODUCT]), ok([]))
        with pytest.raises(ValueError, match="no coupon 'nope'"):
            await call(wc.WooCommerceCreateOrder(), items=[{"product_id": 794}], coupon_codes=["nope"])
        assert "POST wc/v3/orders" not in shop.calls

    async def test_a_coupon_refused_may_leave_an_order(self, shop: Shop) -> None:
        refused = refusal(400, "woocommerce_rest_invalid_coupon", "The minimum spend is <b>&euro;50</b>.")
        shop.answers(ok([PRODUCT]), ok([{"id": 719}]), refused)
        with pytest.raises(WooCommerceError, match=r"minimum spend is €50\. .*may have left an order"):
            await call(wc.WooCommerceCreateOrder(), items=[{"product_id": 794}], coupon_codes=["10off"])

    @pytest.mark.parametrize("country", ["Spain", "es"])
    async def test_a_country_is_a_code(self, shop: Shop, country: str) -> None:
        with pytest.raises(ValueError, match="pattern"):
            await call(wc.WooCommerceCreateOrder(), items=[{"product_id": 794}], billing={"country": country})
        assert not shop.requests


OPEN = {**ORDER, "status": "pending", "is_editable": True}


class TestUpdateOrder:
    async def test_parts_of_an_address(self, shop: Shop) -> None:
        shop.answers(ok(ORDER))
        await call(wc.WooCommerceUpdateOrder(), order_id=727, shipping={"city": "Oakland"}, customer_note="")
        assert shop.calls == ["PUT wc/v3/orders/727"]
        assert shop.sent() == {"shipping": {"city": "Oakland"}, "customer_note": ""}

    async def test_a_new_quantity_goes_with_its_price(self, shop: Shop) -> None:
        shop.answers(ok(OPEN), ok([PRODUCT]), ok(OPEN))
        await call(
            wc.WooCommerceUpdateOrder(),
            order_id=727,
            change_items=[{"item_id": 315, "quantity": 3}, {"item_id": 316, "quantity": 0}],
            add_items=[{"product_id": 794}],
        )
        assert shop.calls == ["GET wc/v3/orders/727", "GET wc/v3/products", "PUT wc/v3/orders/727"]
        assert shop.sent() == {
            "line_items": [
                {"id": 315, "quantity": 3, "subtotal": "9.0000", "total": "9.0000"},
                {"id": 316, "quantity": 0},
                {"product_id": 794, "quantity": 1},
            ]
        }

    async def test_coupons_are_replaced(self, shop: Shop) -> None:
        shop.answers(ok(OPEN), ok(OPEN))
        await call(wc.WooCommerceUpdateOrder(), order_id=727, coupon_codes=[])
        assert shop.sent() == {"coupon_lines": []}

    @pytest.mark.parametrize(
        "arguments", [{"change_items": [{"item_id": 315, "quantity": 1}]}, {"coupon_codes": ["10off"]}]
    )
    async def test_an_order_being_prepared_does_not_change(self, shop: Shop, arguments: dict[str, Any]) -> None:
        shop.answers(ok(ORDER))
        with pytest.raises(ValueError, match="Order 727 is 'processing'"):
            await call(wc.WooCommerceUpdateOrder(), order_id=727, **arguments)
        assert shop.calls == ["GET wc/v3/orders/727"]

    async def test_a_line_of_another_order(self, shop: Shop) -> None:
        shop.answers(ok(OPEN))
        with pytest.raises(ValueError, match="no product line 1. It has: 315, 316"):
            await call(wc.WooCommerceUpdateOrder(), order_id=727, change_items=[{"item_id": 1, "quantity": 1}])
        assert len(shop.requests) == 1

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({}, "Nothing to change"),
            ({"billing": {}}, "Nothing to change"),
            ({"add_items": [{"product_id": 1}], "coupon_codes": ["x"]}, "separate calls"),
        ],
    )
    async def test_refused(self, shop: Shop, arguments: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(wc.WooCommerceUpdateOrder(), order_id=727, **arguments)
        assert not shop.requests


class TestOrderStatus:
    async def test_change(self, shop: Shop) -> None:
        shop.answers(ok(ORDER), ok({**ORDER, "status": "completed"}))
        result = await call(wc.WooCommerceUpdateOrderStatus(), order_id=727, status="wc-completed")
        assert shop.calls == ["GET wc/v3/orders/727", "PUT wc/v3/orders/727"]
        assert shop.sent() == {"status": "completed"}
        assert result == {"id": 727, "previous_status": "processing", "status": "completed", "changed": True}

    async def test_the_same_one_emails_nobody(self, shop: Shop) -> None:
        shop.answers(ok(ORDER))
        result = await call(wc.WooCommerceUpdateOrderStatus(), order_id=727, status="processing")
        assert result["changed"] is False
        assert len(shop.requests) == 1

    async def test_refunded_is_not_a_status_to_set(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="woocommerce_refund_order"):
            await call(wc.WooCommerceUpdateOrderStatus(), order_id=727, status="refunded")
        assert not shop.requests


class TestOrderNote:
    @pytest.mark.parametrize("send", [False, True])
    async def test_note(self, shop: Shop, send: bool) -> None:
        shop.answers(ok({"id": 281, "note": "Hi", "customer_note": send}, status=201))
        arguments = {"send_to_customer": True} if send else {}
        await call(wc.WooCommerceAddOrderNote(), order_id=727, note="Hi", **arguments)
        assert shop.calls == ["POST wc/v3/orders/727/notes"]
        assert shop.sent() == {"note": "Hi", "customer_note": send}


REFUNDED = {"id": 726, "amount": "10.00", "refunded_payment": False}
EARLIER = {
    "id": 725,
    "line_items": [
        {"quantity": -1, "total": "-3.00", "meta_data": [{"key": "_refunded_item_id", "value": "315"}]},
    ],
}


class TestRefund:
    async def test_by_default_no_money_moves_and_nothing_is_restocked(self, shop: Shop) -> None:
        shop.answers(ok(ORDER), ok(REFUNDED, status=201))
        result = await call(wc.WooCommerceRefundOrder(), order_id=727, amount=10)
        assert shop.calls == ["GET wc/v3/orders/727", "POST wc/v3/orders/727/refunds"]
        # Left out, WooCommerce does both.
        assert shop.sent() == {"amount": "10", "api_refund": False, "api_restock": False}
        assert (result["money_returned"], result["left_to_refund"]) == (False, "19.35")

    async def test_items(self, shop: Shop) -> None:
        shop.answers(ok(ORDER), ok({**REFUNDED, "refunded_payment": True}, status=201))
        result = await call(
            wc.WooCommerceRefundOrder(),
            order_id=727,
            amount=16.13,
            reason="Broken",
            items=[{"item_id": 315, "quantity": 1}, {"item_id": 316, "amount": 2.68}, {"item_id": 317}],
            return_money=True,
            restock_items=True,
        )
        assert shop.sent() == {
            "amount": "16.13",
            "reason": "Broken",
            "line_items": [
                {"id": 315, "quantity": 1, "refund_total": 3.0, "refund_tax": [{"id": 75, "refund_total": 0.23}]},
                {"id": 316, "refund_total": 2.68, "refund_tax": [{"id": 75, "refund_total": 0.2}]},
                {"id": 317, "refund_total": 10.0, "refund_tax": []},
            ],
            "api_refund": True,
            "api_restock": True,
        }
        assert result["money_returned"] is True

    async def test_the_last_units_take_what_is_left(self, shop: Shop) -> None:
        # A third of 10.00 is 3.33: with one unit refunded, the other two are 6.67.
        line = {**ORDER["line_items"][0], "quantity": 3, "total": "10.00", "taxes": []}
        order = {**ORDER, "line_items": [line], "refunds": [{"id": 725, "total": "-3.33"}]}
        [done] = EARLIER["line_items"]
        shop.answers(ok(order), ok([{"line_items": [{**done, "total": "-3.33"}]}]), ok(REFUNDED, status=201))
        await call(wc.WooCommerceRefundOrder(), order_id=727, amount=6.67, items=[{"item_id": 315, "quantity": 2}])
        assert shop.calls[1] == "GET wc/v3/orders/727/refunds"
        assert shop.sent()["line_items"][0]["refund_total"] == 6.67

    @pytest.mark.parametrize(
        ("returned", "item", "tax", "amount"),
        [
            ("-0.23", {"quantity": 1}, 0.22, 3.22),
            ("-0.45", {"quantity": 1}, 0.0, 3),
            ("-0.40", {"amount": 1}, 0.05, 1.05),
            ("", {"quantity": 1}, 0.23, 3.23),
        ],
        ids=["the cent it was rounded up by", "all of it", "most of it", "none"],
    )
    async def test_tax_already_returned_is_not_returned_again(
        self, shop: Shop, returned: str, item: dict[str, int], tax: float, amount: float
    ) -> None:
        # Line 315 is 2 units for 6.00 and 0.45 of tax. One went back for 3.00.
        [done] = EARLIER["line_items"]
        earlier = {**done, "taxes": [{"id": 75, "total": returned, "subtotal": returned}]}
        shop.answers(
            ok({**ORDER, "refunds": [{"id": 725, "total": "-3.00"}]}),
            ok([{"line_items": [earlier]}]),
            ok(REFUNDED, status=201),
        )
        await call(wc.WooCommerceRefundOrder(), order_id=727, amount=amount, items=[{"item_id": 315, **item}])
        assert shop.sent()["line_items"][0]["refund_tax"] == [{"id": 75, "refund_total": tax}]

    async def test_currencies_without_cents(self, shop: Shop) -> None:
        line = {**ORDER["line_items"][0], "quantity": 3, "total": "1000", "taxes": [{"id": 75, "total": "100"}]}
        order = {**ORDER, "total": "1100", "line_items": [line], "shipping_lines": []}
        shop.answers(ok(order), ok(REFUNDED, status=201))
        await call(wc.WooCommerceRefundOrder(), order_id=727, amount=366, items=[{"item_id": 315, "quantity": 1}])
        assert shop.sent()["line_items"] == [
            {"id": 315, "quantity": 1, "refund_total": 333.0, "refund_tax": [{"id": 75, "refund_total": 33.0}]}
        ]

    @pytest.mark.parametrize(
        ("earlier", "arguments", "message"),
        [
            (False, {"amount": 29.36}, r"Only 29\.35 USD"),
            (True, {"amount": 26.36}, r"Only 26\.35 USD"),
            (False, {"amount": 5, "items": [{"item_id": 315, "quantity": 1}]}, r"add up to 3\.23 USD"),
            (False, {"amount": 5, "items": [{"item_id": 315, "quantity": 3}]}, "left to refund of line 315: 2"),
            (True, {"amount": 5, "items": [{"item_id": 315, "quantity": 2}]}, "left to refund of line 315: 1"),
            (False, {"amount": 5, "items": [{"item_id": 315, "amount": 6.01}]}, r"Only 6\.00 without tax"),
            (True, {"amount": 5, "items": [{"item_id": 315, "amount": 3.01}]}, r"Only 3\.00 without tax"),
            (False, {"amount": 5, "items": [{"item_id": 315}]}, "give quantity, amount or both"),
            (False, {"amount": 5, "items": [{"item_id": 317, "quantity": 1}]}, "is not a product"),
            (False, {"amount": 5, "items": [{"item_id": 9}]}, "no line 9. It has: 315, 316, 317"),
            (False, {"amount": 5, "items": [{"item_id": 317}, {"item_id": 317}]}, "twice"),
        ],
    )
    async def test_refused_before_anything_is_refunded(
        self, shop: Shop, earlier: bool, arguments: dict[str, Any], message: str
    ) -> None:
        shop.answers(
            ok({**ORDER, "refunds": [{"id": 725, "total": "-3.00"}] if earlier else []}), *([ok([EARLIER])] * earlier)
        )
        with pytest.raises(ValueError, match=message):
            await call(wc.WooCommerceRefundOrder(), order_id=727, **arguments)
        assert {request.method for request in shop.requests} == {"GET"}

    async def test_restocking_needs_units(self, shop: Shop) -> None:
        with pytest.raises(ValueError, match="with their quantity"):
            await call(wc.WooCommerceRefundOrder(), order_id=727, amount=5, restock_items=True)
        assert not shop.requests

    async def test_a_gateway_that_refuses(self, shop: Shop) -> None:
        code = "woocommerce_rest_cannot_create_order_refund"
        message = "The payment gateway for this order does not support automatic refunds."
        shop.answers(ok(ORDER), httpx.Response(500, json={"code": code, "message": message, "data": 500}))
        with pytest.raises(WooCommerceError, match="does not support automatic refunds") as caught:
            await call(wc.WooCommerceRefundOrder(), order_id=727, amount=5, return_money=True)
        assert "may have been made" not in str(caught.value)

    async def test_a_cut_connection_is_not_tried_again(self, shop: Shop) -> None:
        shop.answers(ok(ORDER), httpx.ReadError("cut"))
        with pytest.raises(WooCommerceError, match=r"may have been made \(refunding 5 of order 727\)"):
            await call(wc.WooCommerceRefundOrder(), order_id=727, amount=5, return_money=True)
        assert shop.calls == ["GET wc/v3/orders/727", "POST wc/v3/orders/727/refunds"]


# ---------------------------------------------------------------------------
# Writing the rest
# ---------------------------------------------------------------------------


class TestCustomers:
    async def test_create(self, shop: Shop) -> None:
        shop.answers(ok(CUSTOMER, status=201))
        customer = await call(
            wc.WooCommerceCreateCustomer(),
            email="john.doe@example.com",
            first_name="John",
            billing={"city": "San Francisco"},
        )
        assert shop.calls == ["POST wc/v3/customers"]
        assert shop.sent() == {
            "email": "john.doe@example.com",
            "first_name": "John",
            "billing": {"city": "San Francisco"},
        }
        assert "username" not in customer

    async def test_a_shop_that_makes_no_passwords(self, shop: Shop) -> None:
        shop.answers(
            refusal(400, "rest_missing_callback_param", "Missing parameter(s): password", params=["password"]),
            ok(CUSTOMER, status=201),
        )
        provider = InMemoryTracingProvider.configured(_storage={})
        output = await wc.WooCommerceCreateCustomer(tracing_provider=provider)(email="ana@example.com").collect()
        assert output.status.code == "success"
        password = shop.sent().pop("password")
        assert len(password) >= 32
        [trace] = provider._storage.values()
        assert password not in json.dumps([span.model_dump() for span in trace.values()], default=str)
        assert password not in output.model_dump_json()

    async def test_an_email_that_is_taken_is_not_tried_again(self, shop: Shop) -> None:
        shop.answers(refusal(400, "registration-error-email-exists", 'Taken. <a href="#">Please log in.</a>'))
        with pytest.raises(WooCommerceError, match=r"Taken\. Please log in\.$"):
            await call(wc.WooCommerceCreateCustomer(), email="ana@example.com")
        assert len(shop.requests) == 1

    async def test_update(self, shop: Shop) -> None:
        shop.answers(ok({"id": 25, "role": "customer"}), ok(CUSTOMER))
        await call(wc.WooCommerceUpdateCustomer(), customer_id=25, email="new@example.com")
        assert shop.calls == ["GET wc/v3/customers/25", "PUT wc/v3/customers/25"]
        assert shop.sent() == {"email": "new@example.com"}

    @pytest.mark.parametrize("role", ["administrator", "shop_manager", None])
    async def test_the_accounts_of_the_shop_are_not_touched(self, shop: Shop, role: str | None) -> None:
        shop.answers(ok({"id": 1, "role": role}))
        with pytest.raises(ValueError, match="is not a customer"):
            await call(wc.WooCommerceUpdateCustomer(), customer_id=1, email="new@example.com")
        assert shop.calls == ["GET wc/v3/customers/1"]


class TestCoupons:
    async def test_create(self, shop: Shop) -> None:
        shop.answers(ok({"id": 719, "code": "10off"}, status=201))
        await call(
            wc.WooCommerceCreateCoupon(),
            code="10off",
            discount_type="percent",
            amount=10,
            date_expires="2027-01-01",
            usage_limit=5,
            minimum_amount=100.0,
            category_ids=[9],
            allowed_emails=["*@example.com"],
        )
        assert shop.calls == ["POST wc/v3/coupons"]
        assert shop.sent() == {
            "code": "10off",
            "discount_type": "percent",
            "amount": "10",
            "date_expires": "2027-01-01T00:00:00",
            "usage_limit": 5,
            "minimum_amount": "100",
            "product_categories": [9],
            "email_restrictions": ["*@example.com"],
        }

    async def test_limits_taken_away(self, shop: Shop) -> None:
        shop.answers(ok({"id": 719}))
        await call(wc.WooCommerceUpdateCoupon(), coupon_id=719, date_expires="", usage_limit=0, product_ids=[])
        assert shop.calls == ["PUT wc/v3/coupons/719"]
        assert shop.sent() == {"date_expires": "", "usage_limit": 0, "product_ids": []}

    @pytest.mark.parametrize(
        ("tool", "arguments", "message"),
        [
            (wc.WooCommerceCreateCoupon, {"code": "x", "discount_type": "percent", "amount": 101}, "over 100"),
            (wc.WooCommerceUpdateCoupon, {"coupon_id": 1}, "Nothing to change"),
            (wc.WooCommerceUpdateCoupon, {"coupon_id": 1, "minimum_amount": 5, "maximum_amount": 4}, "higher than"),
        ],
    )
    async def test_refused(self, shop: Shop, tool: Any, arguments: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(tool(), **arguments)
        assert not shop.requests


class TestReviews:
    async def test_moderate(self, shop: Shop) -> None:
        shop.answers(ok({"id": 22, "status": "hold"}), ok({"id": 22, "status": "approved"}))
        review = await call(wc.WooCommerceModerateReview(), review_id=22, status="approved")
        assert shop.calls == ["GET wc/v3/products/reviews/22", "PUT wc/v3/products/reviews/22"]
        assert shop.sent() == {"status": "approved"}
        assert review == {"id": 22, "status": "approved", "previous_status": "hold"}

    async def test_one_that_does_not_exist_in_an_old_shop(self, shop: Shop) -> None:
        shop.answers(refusal(403, "woocommerce_rest_cannot_view", "Sorry, you cannot view this resource."))
        with pytest.raises(WooCommerceError, match="when the review does not exist"):
            await call(wc.WooCommerceModerateReview(), review_id=22, status="approved")
        assert len(shop.requests) == 1


class TestTrash:
    @pytest.mark.parametrize("kind", ["product", "order", "coupon"])
    async def test_never_for_good(self, shop: Shop, kind: str) -> None:
        shop.answers(ok({"id": 7, "code": "x"}))
        result = await call(wc.WooCommerceMoveToTrash(), kind=kind, id=7)
        assert shop.calls == [f"DELETE wc/v3/{kind}s/7"]
        assert shop.params() == {"force": "false"}
        assert result["in_trash"] is True

    CANNOT = (500, "woocommerce_rest_cannot_delete", "The shop_coupon cannot be deleted.")

    async def test_an_old_shop_that_did_it_and_says_it_did_not(self, shop: Shop) -> None:
        shop.answers(refusal(*self.CANNOT), ok({"id": 7, "code": "x", "status": "trash"}))
        assert (await call(wc.WooCommerceMoveToTrash(), kind="coupon", id=7))["in_trash"] is True
        assert shop.calls == ["DELETE wc/v3/coupons/7", "GET wc/v3/coupons/7"]

    async def test_one_that_was_not_moved(self, shop: Shop) -> None:
        shop.answers(refusal(*self.CANNOT), ok({"id": 7, "status": "publish"}))
        with pytest.raises(WooCommerceError, match="cannot be deleted"):
            await call(wc.WooCommerceMoveToTrash(), kind="coupon", id=7)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

PAGE = "<!DOCTYPE html><html><body>Hello</body></html>"


class TestErrors:
    @pytest.mark.parametrize(
        ("reply", "message"),
        [
            (
                refusal(401, "woocommerce_rest_cannot_view", "Sorry, you cannot list resources."),
                "did not recognise the key.*query_string_auth=True.*HTTPS",
            ),
            (
                refusal(401, "woocommerce_rest_authentication_error", "Consumer secret is invalid."),
                r"refused the key: Consumer secret is invalid\. Check it in WooCommerce > Settings",
            ),
            (refusal(403, "woocommerce_rest_cannot_view", "Sorry."), "user the key belongs to may not.*Shop manager"),
            (refusal(404, "woocommerce_rest_product_invalid_id", "Invalid ID."), "does not have it .product 794."),
            (refusal(400, "woocommerce_rest_product_invalid_id", "Invalid ID."), "does not have it .product 794."),
            (refusal(*NO_ROUTE), "does not have this part of the API"),
            (refusal(409, "conflict", "Busy"), r"HTTP 409\): Busy\."),
            (
                refusal(400, "rest_invalid_param", "Invalid parameter(s): sku", params={"sku": "sku is too long."}),
                r"HTTP 400\): sku: sku is too long\.",
            ),
            (httpx.Response(401, text=PAGE), "a firewall, a security plugin or a password"),
            (httpx.Response(403, text=PAGE), "a firewall, a security plugin or a password"),
            (httpx.Response(403, json={"error": "blocked"}), "a firewall, a security plugin or a password"),
            (httpx.Response(404, text=PAGE), r"no WordPress REST API at https://example\.com.*\?rest_route=/"),
            (httpx.Response(200, text=PAGE), "not the WooCommerce API.*maintenance page"),
            (httpx.Response(200, text="Warning: x in y.php\n{}"), "PHP errors printed before"),
            (httpx.Response(200, json="ok"), "not the WooCommerce API"),
            (httpx.Response(302, headers={"location": "https://www.example.com/wp-json/wc/v3/x?a=1"}), "redirects to"),
        ],
    )
    async def test_read(self, shop: Shop, reply: httpx.Response, message: str) -> None:
        shop.answers(reply)
        with pytest.raises(WooCommerceError, match=message) as caught:
            await call(wc.WooCommerceGetProduct(), product_id=794)
        assert caught.value.status == reply.status_code
        assert "may have been made" not in str(caught.value)
        assert len(shop.requests) == 1

    async def test_a_redirect_shows_the_address_to_use(self, shop: Shop) -> None:
        shop.answers(httpx.Response(301, headers={"location": "https://www.example.com/shop/wp-json/wc/v3/x?a=1"}))
        with pytest.raises(WooCommerceError, match=r"redirects to https://www\.example\.com/shop, and"):
            await call(wc.WooCommerceGetProduct(), product_id=794)

    async def test_plain_permalinks_are_not_suggested_twice(self, shop: Shop) -> None:
        shop.answers(httpx.Response(404, text=PAGE))
        with pytest.raises(WooCommerceError, match=r"no WordPress REST API.*Check shop_url\.$"):
            await call(wc.WooCommerceGetProduct(shop_url=f"{SHOP}/?rest_route=/"), product_id=794)

    async def test_a_byte_order_mark_is_not_an_error(self, shop: Shop) -> None:
        shop.answers(httpx.Response(200, content=b"\xef\xbb\xbf" + json.dumps(PRODUCT).encode()))
        assert (await call(wc.WooCommerceGetProduct(), product_id=794))["id"] == 794

    async def test_long_messages_are_cut(self, shop: Shop) -> None:
        shop.answers(refusal(400, "x", "x" * 5_000))
        with pytest.raises(WooCommerceError) as caught:
            await call(wc.WooCommerceGetProduct(), product_id=794)
        assert len(str(caught.value)) < 1_100


class TestTryingAgain:
    @pytest.mark.parametrize(
        ("failures", "waits"),
        [
            ([httpx.Response(429, headers={"Retry-After": "3"}, json={})], [3.0]),
            ([httpx.Response(429, text=PAGE), httpx.Response(502, text=PAGE)], [1.0, 2.0]),
            ([httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, text=PAGE)], [1.0]),
            ([httpx.ReadError("cut")], [1.0]),
            ([httpx.RemoteProtocolError("Server disconnected")], [1.0]),
        ],
        ids=["the shop says when", "twice", "as a date", "cut", "closed"],
    )
    async def test_a_read(self, shop: Shop, failures: list[Reply], waits: list[float]) -> None:
        shop.answers(*failures, ok(PRODUCT))
        assert (await call(wc.WooCommerceGetProduct(), product_id=794))["id"] == 794
        assert shop.waits == waits

    @pytest.mark.parametrize(
        ("reply", "message"),
        [
            (httpx.Response(429, text=PAGE), "too many .*Try again later"),
            (httpx.Response(502, text=PAGE), r"failed \(HTTP 502\) without saying why"),
            (httpx.Response(503, text=PAGE), "may be in maintenance"),
            (httpx.ReadError("cut"), "Could not reach the shop.*ReadError: cut"),
        ],
    )
    async def test_a_read_gives_up(self, shop: Shop, reply: Reply, message: str) -> None:
        shop.answers(reply, reply, reply)
        with pytest.raises(WooCommerceError, match=message):
            await call(wc.WooCommerceGetProduct(), product_id=794)
        assert len(shop.requests) == 3

    @pytest.mark.parametrize(
        ("reply", "message"),
        [
            (
                httpx.Response(
                    503,
                    headers={"Retry-After": "600"},
                    json={"code": "wp_die", "message": "Briefly unavailable for scheduled maintenance."},
                ),
                "HTTP 503.*Briefly unavailable",
            ),
            (httpx.Response(429, headers={"Retry-After": "120"}, text=PAGE), "Try again in 120 seconds"),
            (httpx.ReadTimeout(""), "Could not reach the shop.*ReadTimeout"),
            (httpx.ConnectError("refused"), "Could not reach the shop.*ConnectError: refused"),
        ],
        ids=["maintenance", "a long wait", "timeout", "refused"],
    )
    async def test_a_read_that_is_not_worth_repeating(self, shop: Shop, reply: Reply, message: str) -> None:
        shop.answers(reply)
        with pytest.raises(WooCommerceError, match=message) as caught:
            await call(wc.WooCommerceGetProduct(), product_id=794)
        assert "may have been made" not in str(caught.value)
        assert (len(shop.requests), shop.waits) == (1, [])

    @pytest.mark.parametrize(
        ("reply", "unsure"),
        [
            (httpx.ReadTimeout(""), True),
            (httpx.ReadError("cut"), True),
            (httpx.RemoteProtocolError("Server disconnected"), True),
            (httpx.ConnectTimeout(""), False),
            (httpx.ConnectError("refused"), False),
            (httpx.Response(429, headers={"Retry-After": "1"}, json={}), False),
            (httpx.Response(504, text=PAGE), True),
            (httpx.Response(200, text="Warning: x"), True),
            (refusal(500, "internal_server_error", "<p>There has been a critical error.</p>"), True),
            (refusal(500, "woocommerce_rest_cannot_create", "No."), False),
            (refusal(400, "woocommerce_rest_invalid_sku", "No."), False),
        ],
        ids=[
            "read timeout",
            "cut",
            "closed",
            "connect timeout",
            "refused",
            "too many",
            "gateway timeout",
            "unreadable",
            "fatal error",
            "server refusal",
            "refusal",
        ],
    )
    async def test_a_write_is_sent_once(self, shop: Shop, reply: Reply, unsure: bool) -> None:
        shop.answers(reply)
        with pytest.raises(WooCommerceError) as caught:
            await call(wc.WooCommerceUpdateProduct(), product_id=794, name="x")
        assert ("may have been made (updating product 794)" in str(caught.value)) is unsure
        assert (len(shop.requests), shop.waits) == (1, [])


class TestTheKeyStaysOut:
    """Whole runs, as an agent makes them: what is stored, logged and shown."""

    @pytest.mark.parametrize("in_query", [False, True], ids=["header", "address"])
    @pytest.mark.parametrize(
        "reply",
        [
            ok({**PRODUCT, "description": f"{KEY} {SECRET} {BASIC}"}),
            refusal(401, "woocommerce_rest_authentication_error", f"Bad key {KEY} {SECRET} ({BASIC})"),
            httpx.Response(302, headers={"location": f"https://{KEY}@example.com/x/?consumer_secret={SECRET}"}),
            httpx.ConnectError(f"failed with {KEY} {SECRET} {BASIC}"),
        ],
        ids=["success", "refused", "redirect", "unreachable"],
    )
    async def test_run(
        self,
        shop: Shop,
        reply: Reply,
        in_query: bool,
        caplog: pytest.LogCaptureFixture,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        caplog.set_level(logging.DEBUG)
        provider = InMemoryTracingProvider.configured(_storage={})
        shop.answers(reply)
        tool = wc.WooCommerceGetProduct(
            consumer_key=KEY,
            consumer_secret=SECRET,
            shop_url=SHOP,
            query_string_auth=in_query,
            tracing_provider=provider,
        )
        output = await tool(product_id=794).collect()
        assert len(shop.requests) == 1
        [trace] = provider._storage.values()
        [span] = trace.values()
        out, err = capfd.readouterr()
        shown = (output.model_dump_json(), json.dumps(span.model_dump(), default=str), caplog.text, out, err)
        for text in shown:
            for secret in (KEY, SECRET, BASIC):
                assert secret not in text
