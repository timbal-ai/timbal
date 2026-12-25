"""WooCommerce tools over the shop's REST API v3 (``<shop>/wp-json/wc/v3``): catalog, stock, orders, customers,
coupons, reviews, sales reports and the shop's own settings.

Connection, first match wins for each value:

- Tool fields ``consumer_key``, ``consumer_secret`` and ``shop_url``.
- ``Integration("woocommerce")`` credentials with those same names.
- Env ``WOOCOMMERCE_CONSUMER_KEY``, ``WOOCOMMERCE_CONSUMER_SECRET`` and ``WOOCOMMERCE_SHOP_URL``, read only without an
  integration, so a server's settings never complete someone else's connection.

``shop_url`` is the WordPress address of the shop, with its folder if it has one (``https://example.com/shop``). With
plain permalinks there is no ``/wp-json``: write it as ``https://example.com/?rest_route=/``. It is never an argument
of a tool, so the key goes to the configured shop only, and redirects are not followed. The key is created in
WooCommerce > Settings > Advanced > REST API: its Read or Read/Write permission and the role of the user it belongs to
are the permission boundary.

Only HTTPS. Over plain HTTP WooCommerce asks for an OAuth 1.0a signature, which covers the address of a request and not
its JSON body, and customers' data would travel in clear.

The key goes in the ``Authorization`` header. Some servers drop it. For those, ``query_string_auth`` uses WooCommerce's
own alternative, the key in the address. It is added below httpx, which logs the address of every request, so it stays
out of this side's logs, traces and errors. The shop's own access log will hold it.

What the documentation (https://developer.woocommerce.com/docs/apis/rest-api/) leaves out was read in the source of
WooCommerce and checked against 7.9 and 11.4:

- Lists such as ``images`` and ``categories`` replace what the record had. ``meta_data`` and addresses are merged.
- Some values are dropped without an error: an unknown category, stock on a shop that keeps none, the price of a
  variable product. The tools compare the answer with what was sent and list the difference under ``not_saved``.
- Before 11.1 WooCommerce only reads the key when ``wp-json/`` followed by the API's name is in the address, even with
  plain permalinks. Hence the ``_via`` parameter, which nothing else reads.
- ``wc/v3/reports/sales`` leaves out, before 11.1, the orders in WooCommerce's own tables (the default since 8.2).
  Sales come from the endpoints behind WooCommerce > Analytics instead, which are not in the REST documentation.

Reading tools declare ``read_only``. The others change the shop.
"""

import asyncio
import base64
import html
import json
import logging
import os
import re
import secrets
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple
from urllib.parse import unquote, urlencode

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ..core.tool import Tool
from ..errors import CredentialNotAvailable
from ..platform.integrations import Integration
from ._address import login_address, origin

if TYPE_CHECKING:
    import httpx

_PROVIDER = "WooCommerce"
_KEYS_PAGE = "WooCommerce > Settings > Advanced > REST API"
_CREDENTIALS = {
    "consumer_key": "WOOCOMMERCE_CONSUMER_KEY",
    "consumer_secret": "WOOCOMMERCE_CONSUMER_SECRET",
    "shop_url": "WOOCOMMERCE_SHOP_URL",
}

_MAX_MESSAGE = 1_000
#: The most WooCommerce returns in a page.
_MAX_PAGE = 100
_READ_ATTEMPTS = 3
#: Longest wait before repeating a read. WordPress asks for 10 minutes while it updates itself.
_MAX_WAIT = 10.0
_MAX_ZONES = 25

_TAG = re.compile(r"<[^>]*>")
_KEY_IN_ADDRESS = re.compile(r"(consumer_(?:key|secret))=[^&\s'\">;]+")
_SLUG = r"^[a-z0-9_-]+$"

_PRODUCT_SUMMARY = (
    "id",
    "parent_id",
    "name",
    "type",
    "status",
    "sku",
    "price",
    "regular_price",
    "sale_price",
    "on_sale",
    "manage_stock",
    "stock_quantity",
    "stock_status",
    "categories",
    "permalink",
    "date_modified",
)
_PRODUCT_FIELDS = (
    *_PRODUCT_SUMMARY,
    "slug",
    "date_created",
    "featured",
    "catalog_visibility",
    "description",
    "short_description",
    "global_unique_id",
    "date_on_sale_from",
    "date_on_sale_to",
    "total_sales",
    "virtual",
    "downloadable",
    "external_url",
    "button_text",
    "tax_status",
    "tax_class",
    "backorders",
    "low_stock_amount",
    "sold_individually",
    "weight",
    "dimensions",
    "shipping_class",
    "reviews_allowed",
    "average_rating",
    "rating_count",
    "upsell_ids",
    "cross_sell_ids",
    "purchase_note",
    "tags",
    "brands",
    "images",
    "attributes",
    "default_attributes",
    "variations",
    "grouped_products",
    "menu_order",
)
_VARIATION_FIELDS = (
    "id",
    "status",
    "sku",
    "global_unique_id",
    "price",
    "regular_price",
    "sale_price",
    "date_on_sale_from",
    "date_on_sale_to",
    "on_sale",
    "manage_stock",
    "stock_quantity",
    "stock_status",
    "backorders",
    "weight",
    "dimensions",
    "attributes",
    "image",
    "description",
    "date_modified",
)
_TERM_FIELDS = ("id", "name", "slug", "parent", "description", "count", "type")
_ORDER_SUMMARY = (
    "id",
    "number",
    "status",
    "currency",
    "total",
    "date_created",
    "date_paid",
    "customer_id",
    "payment_method_title",
)
_ORDER_FIELDS = (
    *_ORDER_SUMMARY,
    "date_modified",
    "date_completed",
    "prices_include_tax",
    "discount_total",
    "discount_tax",
    "shipping_total",
    "shipping_tax",
    "total_tax",
    "billing",
    "shipping",
    "payment_method",
    "transaction_id",
    "customer_note",
    "created_via",
    "line_items",
    "shipping_lines",
    "fee_lines",
    "coupon_lines",
    "refunds",
    "needs_payment",
    "is_editable",
)
_ORDER_LINES = ("line_items", "shipping_lines", "fee_lines")
_LINE_FIELDS = (
    "id",
    "name",
    "code",
    "method_title",
    "method_id",
    "product_id",
    "variation_id",
    "sku",
    "quantity",
    "price",
    "subtotal",
    "total",
    "total_tax",
    "taxes",
    "discount",
    "discount_tax",
)
_NOTE_FIELDS = ("id", "author", "date_created", "note", "customer_note")
_CUSTOMER_FIELDS = (
    "id",
    "email",
    "first_name",
    "last_name",
    "role",
    "is_paying_customer",
    "billing",
    "shipping",
    "date_created",
)
_COUPON_FIELDS = (
    "id",
    "code",
    "discount_type",
    "amount",
    "description",
    "date_expires",
    "usage_count",
    "usage_limit",
    "usage_limit_per_user",
    "limit_usage_to_x_items",
    "individual_use",
    "free_shipping",
    "minimum_amount",
    "maximum_amount",
    "product_ids",
    "excluded_product_ids",
    "product_categories",
    "excluded_product_categories",
    "exclude_sale_items",
    "email_restrictions",
    "date_created",
)
_REVIEW_FIELDS = (
    "id",
    "date_created",
    "product_id",
    "product_name",
    "status",
    "rating",
    "review",
    "reviewer",
    "reviewer_email",
    "verified",
)
_TAX_RATE_FIELDS = (
    "id",
    "country",
    "state",
    "postcodes",
    "cities",
    "rate",
    "name",
    "class",
    "priority",
    "compound",
    "shipping",
)
#: What a shipping method charges. The settings of a method added by a plugin may hold the keys of a courier.
_SHIPPING_SETTINGS = {
    "flat_rate": ("cost", "no_class_cost", "type", "tax_status"),
    "free_shipping": ("requires", "min_amount", "ignore_discounts"),
    "local_pickup": ("cost", "tax_status"),
}
#: Roles of people who only buy. Whoever changes the email of another account can take it over.
_BUYER_ROLES = frozenset({"customer", "subscriber"})

_TERM_ROUTES = {
    "category": "wc/v3/products/categories",
    "tag": "wc/v3/products/tags",
    "brand": "wc/v3/products/brands",
    "shipping_class": "wc/v3/products/shipping_classes",
    "attribute": "wc/v3/products/attributes",
    "attribute_value": "wc/v3/products/attributes/{attribute_id}/terms",
}
TermKind = Literal["category", "tag", "brand", "shipping_class", "attribute", "attribute_value"]
StockStatus = Literal["instock", "outofstock", "onbackorder"]
MetaData = dict[str, str | int | float | bool | None]


class WooCommerceError(ValueError):
    """The shop refused a request, or what answered is not WooCommerce."""

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class _Connection(NamedTuple):
    url: str
    """The shop's address, without a trailing slash."""
    plain: bool
    """The shop has plain permalinks: the route goes in ``rest_route`` instead of the path."""
    consumer_key: str
    consumer_secret: str
    in_query: bool

    def scrub(self, text: str) -> str:
        """`text` without the key, as it is or as the login header carries it."""
        pair = base64.b64encode(f"{self.consumer_key}:{self.consumer_secret}".encode()).decode()
        for secret in (self.consumer_key, self.consumer_secret, pair):
            text = text.replace(secret, "[key]")
        return text

    def address(self, route: str, params: dict[str, Any]) -> str:
        given = {name: _query_value(value) for name, value in params.items() if value is not None}
        if self.plain:
            given = {"rest_route": f"/{route}", **given}
            if route:
                given["_via"] = f"wp-json/{route}"
        # The slashes stay as they are: WooCommerce looks for "wp-json/wc/" in the address before decoding it.
        query = f"?{urlencode(given, safe='/,:')}" if given else ""
        return f"{self.url}/{'' if self.plain else f'wp-json/{route}'}{query}"


def _query_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list | tuple):
        return ",".join(map(str, value))
    return _number(value) if isinstance(value, float) else str(value)


def _secret(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    return (str(value).strip() or None) if value is not None else None


def _shop_address(shop_url: str) -> tuple[str, bool]:
    """The base address of the shop, and whether it has plain permalinks.

    The messages never repeat `shop_url`: WooCommerce documents a form of it that carries the key.
    """
    import httpx

    expected = "WooCommerce shop_url must be the address of the shop, such as https://example.com/shop"
    try:
        url = httpx.URL(login_address(None, shop_url, provider=_PROVIDER) or "")
    except httpx.InvalidURL:
        raise ValueError(f"{expected}.") from None
    path, _, query = url.raw_path.decode("ascii").partition("?")
    plain = unquote(query).rstrip("/") == "rest_route="
    if url.userinfo or url.fragment or (query and not plain):
        raise ValueError(f"{expected}, with nothing else in it. The key goes in consumer_key and consumer_secret.")
    if url.scheme == "http" and url.raw_host:
        raise ValueError(
            "WooCommerce tools only work over HTTPS. Over plain HTTP the key and the customers' data could be read "
            "on the way. Install a certificate in the shop and use its https:// address."
        )
    if url.scheme != "https" or not url.raw_host:
        raise ValueError(f"{expected}.")
    path = re.sub(r"/(wp-json(/.*)?|index\.php)?$", "", path.rstrip("/"))
    return f"{origin(url)}{path}", plain


async def _connect(tool: Any) -> _Connection:
    given: dict[str, Any] = {}
    env_vars: dict[str, str] = {}
    if isinstance(tool.integration, Integration):
        given = await tool.integration.resolve()
    else:
        env_vars = _CREDENTIALS
    found = {
        name: _secret(getattr(tool, name)) or _secret(given.get(name)) or _secret(os.getenv(env_vars.get(name, "")))
        for name in _CREDENTIALS
    }
    missing = [name for name, value in found.items() if not value]
    if missing:
        error = CredentialNotAvailable(
            _PROVIDER, missing=missing, env_vars=[env_vars[name] for name in missing if name in env_vars]
        )
        # That error lets the platform run the tool with a connection of its own: never when this one names a shop
        # or a key, which would then be another shop.
        raise error if len(missing) == len(found) and not given else ValueError(str(error))
    key, secret = str(found["consumer_key"]), str(found["consumer_secret"])
    if key.startswith("cs_") or secret.startswith("ck_"):
        raise ValueError(
            "The WooCommerce key is the wrong way round: consumer_key starts with ck_ and consumer_secret with cs_."
        )
    url, plain = _shop_address(str(found["shop_url"]))
    return _Connection(url, plain, key, secret, bool(tool.query_string_auth))


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


class _KeyFilter(logging.Filter):
    """Takes the key out of httpcore's debug log. WordPress repeats the address of a request, key included, in the
    ``Link`` header of a list."""

    def filter(self, record: logging.LogRecord) -> bool:
        text = record.getMessage()
        if "consumer_" in text:
            record.msg, record.args = _KEY_IN_ADDRESS.sub(r"\1=[key]", text), ()
        return True


_KEY_FILTER = _KeyFilter()


class _Answer(NamedTuple):
    content: Any
    total: int | None
    pages: int | None


async def _pause(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _count(value: str | None) -> int | None:
    return int(value) if value is not None and value.strip().isdigit() else None


def _retry_wait(response: "httpx.Response", attempt: int) -> float | None:
    """Seconds to wait before asking again, or None when asking again is pointless."""
    if response.status_code not in (429, 502, 503, 504):
        return None
    asked = _count(response.headers.get("Retry-After"))
    wait = float(asked) if asked is not None else 2.0 ** (attempt - 1)
    return wait if wait <= _MAX_WAIT else None


def _plain_text(text: Any) -> str:
    """A message of WordPress without its HTML."""
    words = " ".join(html.unescape(_TAG.sub(" ", str(text or ""))).split())
    return re.sub(r" (?=[.,;:])", "", words)


def _moved_to(response: "httpx.Response") -> str:
    """The address a redirect points to, without what may follow it."""
    import httpx

    try:
        target = response.url.join(response.headers.get("location", ""))
        path = target.raw_path.decode("ascii").split("?")[0]
        return f"{origin(target)}{path.split('/wp-json')[0].rstrip('/')}"
    except (httpx.InvalidURL, UnicodeDecodeError):
        return "another address"


class _Shop:
    """The configured shop, for as long as one tool call lasts."""

    def __init__(self, connection: _Connection) -> None:
        import httpx

        self._connection = connection
        if connection.in_query:
            logging.getLogger("httpcore.http11").addFilter(_KEY_FILTER)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=10.0),
            follow_redirects=False,
            auth=None if connection.in_query else httpx.BasicAuth(connection.consumer_key, connection.consumer_secret),
        )

    async def __aenter__(self) -> "_Shop":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self._client.aclose()

    async def get(self, route: str, what: str, **params: Any) -> _Answer:
        return await self._send("GET", route, what, params=params)

    async def record(self, route: str, what: str, **params: Any) -> dict[str, Any]:
        return self._object((await self.get(route, what, **params)).content, what)

    async def records(self, route: str, what: str, **params: Any) -> tuple[list[dict[str, Any]], _Answer]:
        answer = await self.get(route, what, **params)
        if not isinstance(answer.content, list):
            raise WooCommerceError(f"The shop answered something that is not a list ({what}).")
        return answer.content, answer

    async def write(self, method: str, route: str, what: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """One change, sent once. `what` says it in words, such as "updating product 10"."""
        params = {"force": False} if method == "DELETE" else {}
        return self._object((await self._send(method, route, what, params=params, body=body)).content, what)

    @staticmethod
    def _object(content: Any, what: str) -> dict[str, Any]:
        if not isinstance(content, dict):
            raise WooCommerceError(f"The shop answered something that is not a record ({what}).")
        return content

    async def _send(
        self, method: str, route: str, what: str, *, params: dict[str, Any], body: dict[str, Any] | None = None
    ) -> _Answer:
        import httpx

        connection = self._connection
        url = httpx.URL(connection.address(route, params))
        extensions: dict[str, Any] = {}
        if connection.in_query:
            keys = urlencode(
                {"consumer_key": connection.consumer_key, "consumer_secret": connection.consumer_secret}
            ).encode()
            extensions["target"] = url.raw_path + (b"&" if url.query else b"?") + keys

        attempts = _READ_ATTEMPTS if method == "GET" else 1
        for attempt in range(1, attempts + 1):
            try:
                response = await self._client.request(
                    method, url, json=body, headers={"Accept": "application/json"}, extensions=extensions
                )
            except httpx.RequestError as exc:
                if attempt < attempts and isinstance(exc, httpx.ReadError | httpx.RemoteProtocolError):
                    await _pause(2.0 ** (attempt - 1))
                    continue
                raise self._unreachable(exc, method, what) from None
            wait = _retry_wait(response, attempt)
            if attempt == attempts or wait is None:
                break
            await _pause(wait)

        try:
            # Some shops send a byte order mark first.
            content = json.loads(connection.scrub(response.content.decode("utf-8-sig", "replace")))
        except ValueError:
            content = None
        if response.status_code >= 300 or not isinstance(content, dict | list):
            raise self._refused(response, content, method, what)
        return _Answer(
            content, _count(response.headers.get("X-WP-Total")), _count(response.headers.get("X-WP-TotalPages"))
        )

    def _unreachable(self, exc: "httpx.RequestError", method: str, what: str) -> WooCommerceError:
        import httpx

        shop = self._connection.url
        reason = self._connection.scrub(f"{type(exc).__name__}: {exc}".rstrip(": "))
        if method == "GET" or isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
            return WooCommerceError(f"Could not reach the shop at {shop} ({reason}).")
        return WooCommerceError(
            f"The connection to the shop at {shop} failed before it answered ({reason}). {_maybe_done(what)}"
        )

    def _refused(self, response: "httpx.Response", content: Any, method: str, what: str) -> WooCommerceError:
        """What went wrong, in words that say how to fix it."""
        status = response.status_code
        shop = self._connection.url
        error = content if isinstance(content, dict) and content.get("code") and "message" in content else None
        code = str(error["code"]) if error else None
        detail = _error_detail(error) if error else ""

        if 300 <= status < 400:
            message = (
                f"The shop at {shop} redirects to {_moved_to(response)}, and the key is not sent along. "
                "Set shop_url to the address the shop itself uses."
            )
        elif status == 429:
            wait = response.headers.get("Retry-After", "")
            message = f"The shop is refusing requests for now because it had too many ({what}, HTTP 429)."
            message += f" Try again in {wait} seconds." if _count(wait) is not None else " Try again later."
        elif code is None:
            message = _not_woocommerce(status, shop, self._connection.plain)
        elif status == 401 and code == "woocommerce_rest_authentication_error":
            message = f"The shop refused the key: {detail} Check it in {_KEYS_PAGE}."
        elif status == 401:
            message = (
                f"The shop did not recognise the key ({detail}) Check consumer_key. If it is right, the web server is "
                "probably dropping the Authorization header, and query_string_auth=True on the tool avoids it, or "
                "the shop is behind a proxy and does not know it is on HTTPS."
            )
        elif status == 403:
            message = (
                f"The user the key belongs to may not do this ({what}): {detail} "
                f"The key acts with that user's role; Shop manager is enough. See it in {_KEYS_PAGE}."
            )
        elif code == "rest_no_route":
            message = (
                f"The shop at {shop} does not have this part of the API ({what}). WooCommerce may be inactive there, "
                "or older than the version that added it."
            )
        elif code == "woocommerce_rest_invalid_product_id" and method != "GET" and "variation" in detail:
            message = f"That id is a variation, not a product ({what}). Use the tools for variations, with its product."
        elif status == 503:
            message = f"The shop at {shop} is not answering requests ({what}, HTTP 503): {detail}"
        elif status == 410:
            message = f"It is already in the trash ({what}): {detail}"
        elif status == 404 or code.endswith("_invalid_id"):
            message = f"The shop does not have it ({what}): {detail}"
        else:
            message = f"WooCommerce refused the request ({what}, HTTP {status}): {detail}"
        # A server error that WooCommerce did not word itself says nothing about how far the change went.
        cut_short = status >= 500 and (code is None or code == "internal_server_error")
        if method != "GET" and (status < 300 or cut_short):
            message = f"{message} {_maybe_done(what)}"
        message = self._connection.scrub(message)
        if len(message) > _MAX_MESSAGE:
            message = f"{message[:_MAX_MESSAGE]}..."
        return WooCommerceError(message, status=status, code=code)


def _maybe_done(what: str) -> str:
    return f"The change may have been made ({what}): check it in the shop before trying again."


def _error_detail(error: dict[str, Any]) -> str:
    """The message of a WordPress error, with the reason for each parameter and the record it clashes with."""
    detail = _plain_text(error.get("message")) or "no reason given"
    data = error.get("data")
    if isinstance(data, dict):
        params = data.get("params")
        if isinstance(params, dict) and params:
            detail = "; ".join(f"{name}: {_plain_text(reason)}" for name, reason in params.items())
        if data.get("resource_id"):
            detail = f"{detail.rstrip('.')} (id {data['resource_id']})"
    return detail if detail.endswith((".", "!", "?")) else f"{detail}."


def _not_woocommerce(status: int, shop: str, plain: bool) -> str:
    """The message for an answer that WordPress did not write: usually a web page."""
    if status in (401, 403, 406):
        return (
            f"Something in front of the shop at {shop} refused the request (HTTP {status}) before WooCommerce saw it: "
            "a firewall, a security plugin or a password on the site. Let the REST API through there."
        )
    if status == 404:
        return f"There is no WordPress REST API at {shop}. Check shop_url" + (
            "."
            if plain
            else ", with its folder if it has one. If the shop has plain permalinks, write shop_url as "
            "https://example.com/?rest_route=/"
        )
    if status == 503:
        return f"The shop at {shop} is not answering requests (HTTP 503). It may be in maintenance or overloaded."
    if status >= 500:
        return f"The server of the shop at {shop} failed (HTTP {status}) without saying why. Its error log will."
    return (
        f"The shop at {shop} answered with something that is not the WooCommerce API (HTTP {status}). It may be a "
        "maintenance page, a firewall's check or PHP errors printed before the answer."
    )


async def _open(tool: Any) -> _Shop:
    return _Shop(await _connect(tool))


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _only(record: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(record, dict):
        return {}
    return {name: record[name] for name in fields if name in record}


def _names(terms: Any) -> list[dict[str, Any]]:
    return [_only(term, ("id", "name")) for term in terms or []]


def _product(record: dict[str, Any], fields: tuple[str, ...] = _PRODUCT_FIELDS) -> dict[str, Any]:
    product = _only(record, fields)
    for name in ("categories", "tags", "brands"):
        if name in product:
            product[name] = _names(product[name])
    if "images" in product:
        product["images"] = [_only(image, ("id", "src", "name", "alt")) for image in product["images"] or []]
    if not product.get("parent_id"):  # only a variation has one
        product.pop("parent_id", None)
    return product


def _variation(record: dict[str, Any]) -> dict[str, Any]:
    variation = _only(record, _VARIATION_FIELDS)
    if "image" in variation:
        variation["image"] = _only(variation["image"], ("id", "src")) or None
    return variation


def _order_line(line: dict[str, Any]) -> dict[str, Any]:
    kept = _only(line, _LINE_FIELDS)
    # What the customer chose, such as a size. The ones that start with "_" are plugins' own notes.
    chosen = {
        str(meta["key"]): meta.get("value")
        for meta in line.get("meta_data") or []
        if isinstance(meta, dict) and meta.get("key") and not str(meta["key"]).startswith("_")
    }
    return {**kept, "options": chosen} if chosen else kept


def _order(record: dict[str, Any]) -> dict[str, Any]:
    order = _only(record, _ORDER_FIELDS)
    for name in (*_ORDER_LINES, "coupon_lines"):
        if name in order:
            order[name] = [_order_line(line) for line in order[name] or []]
    return order


def _order_summary(record: dict[str, Any]) -> dict[str, Any]:
    billing = record.get("billing") or {}
    return {
        **_only(record, _ORDER_SUMMARY),
        "customer_name": f"{billing.get('first_name', '')} {billing.get('last_name', '')}".strip(),
        "customer_email": billing.get("email", ""),
        "units": sum(line.get("quantity") or 0 for line in record.get("line_items") or []),
    }


def _meta_data(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [_only(meta, ("key", "value")) for meta in record.get("meta_data") or []]


def _moment(value: str, *, end: bool = False) -> datetime:
    """A date in the shop's time zone. As the end of a range, a day alone means until its last second."""
    try:
        moment = datetime.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(f"{value!r} is not a date. Use YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS.") from None
    if moment.tzinfo is not None:
        raise ValueError("WooCommerce dates are in the shop's own time zone. Leave the offset out.")
    if end and len(value.strip()) <= 10:
        moment = moment.replace(hour=23, minute=59, second=59)
    return moment.replace(microsecond=0)


def _range(since: str | None, until: str | None) -> tuple[datetime | None, datetime | None]:
    low = _moment(since) if since is not None else None
    high = _moment(until, end=True) if until is not None else None
    if low and high and low > high:
        raise ValueError(f"The dates are the wrong way round: {low} is after {high}.")
    return low, high


def _between(since: str | None, until: str | None) -> tuple[str | None, str | None]:
    """The `after` and `before` of a list, which leave out the moments themselves."""
    low, high = _range(since, until)
    second = timedelta(seconds=1)
    return (low - second).isoformat() if low else None, (high + second).isoformat() if high else None


def _page(items: list[dict[str, Any]], answer: _Answer, page: int, limit: int, received: int) -> dict[str, Any]:
    more = page < answer.pages if answer.pages is not None else received >= limit
    # Past the last page, orders in WooCommerce's own tables come with a total of 0.
    total = answer.total if received or page == 1 else answer.total or None
    return {
        "items": items,
        "count": len(items),
        "total": total,
        "page": page,
        "next_page": page + 1 if more else None,
    }


async def _find_product(shop: _Shop, product_id: int, *fields: str) -> dict[str, Any]:
    return await shop.record(
        f"wc/v3/products/{product_id}", f"product {product_id}", _fields=("id", "type", "parent_id", *fields)
    )


async def _parent_product(shop: _Shop, product_id: int, *fields: str) -> dict[str, Any]:
    """A product that has variations. WooCommerce lists and creates them under any other without a word."""
    product = await _find_product(shop, product_id, *fields)
    if product.get("type") != "variable":
        kind = product.get("type")
        also = f" It is a variation of product {product.get('parent_id')}." if kind == "variation" else ""
        raise ValueError(f"Product {product_id} is of type {kind!r}: only 'variable' products have variations.{also}")
    return product


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


class WooCommerceImage(BaseModel):
    """An image of the shop, or one for it to download."""

    model_config = ConfigDict(extra="forbid")

    id: int | None = Field(None, ge=1, description="Id of an image already in the shop.")
    src: str | None = Field(
        None, pattern=r"^https?://", description="Public address the shop downloads it from. Not with id."
    )
    name: str | None = Field(None, description="Title.")
    alt: str | None = Field(None, description="Alternative text.")


class WooCommerceProductAttribute(BaseModel):
    """An attribute of a product, such as its sizes."""

    model_config = ConfigDict(extra="forbid")

    id: int | None = Field(None, ge=1, description="Id of a global attribute, from woocommerce_list_terms.")
    name: str | None = Field(None, description="Name, for an attribute of this product alone. Not with id.")
    options: list[str] = Field(min_length=1, description="Its values, e.g. ['S', 'M', 'L'].")
    variation: bool = Field(False, description="Use it to tell the variations of a variable product apart.")
    visible: bool = Field(True, description="Show it on the product page.")


class WooCommerceOption(BaseModel):
    """The value a variation has for one attribute of its product."""

    model_config = ConfigDict(extra="forbid")

    attribute: str = Field(description="Name of the attribute in the product, e.g. 'Size'.")
    value: str = Field(description="One of its values there, e.g. 'M'.")


class WooCommerceAddress(BaseModel):
    """An address. As a change, only the parts given are replaced."""

    model_config = ConfigDict(extra="forbid")

    first_name: str | None = None
    last_name: str | None = None
    company: str | None = None
    address_1: str | None = None
    address_2: str | None = None
    city: str | None = None
    state: str | None = Field(None, description="Code of the state or province in WooCommerce, e.g. 'CA' or 'GI'.")
    postcode: str | None = None
    country: str | None = Field(None, pattern="^[A-Z]{2}$", description="ISO 3166 code of two letters, e.g. 'ES'.")
    phone: str | None = None


class WooCommerceBillingAddress(WooCommerceAddress):
    """A billing address, which also has the email WooCommerce writes to."""

    email: str | None = None


class WooCommerceOrderItem(BaseModel):
    """A product to put in an order."""

    model_config = ConfigDict(extra="forbid")

    product_id: int = Field(ge=1)
    variation_id: int | None = Field(None, ge=1, description="Required if the product is variable.")
    quantity: int = Field(1, ge=1)
    unit_price: float | None = Field(
        None, ge=0, allow_inf_nan=False, description="Price of one unit without tax, instead of the shop's."
    )


class WooCommerceQuantityChange(BaseModel):
    """A new quantity for a line an order already has."""

    model_config = ConfigDict(extra="forbid")

    item_id: int = Field(ge=1, description="Id of the line in line_items of the order.")
    quantity: int = Field(ge=0, description="New quantity. 0 takes the line out.")


class WooCommerceShippingLine(BaseModel):
    """What an order charges for shipping."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="Name the customer sees, e.g. 'Flat rate'.")
    total: float = Field(ge=0, allow_inf_nan=False, description="Cost without tax.")
    method_id: str = Field("flat_rate", description="Shipping method: flat_rate, free_shipping, local_pickup...")


class WooCommerceFee(BaseModel):
    """An extra charge in an order."""

    model_config = ConfigDict(extra="forbid")

    name: str
    total: float = Field(allow_inf_nan=False, description="Amount without tax. Negative for a discount.")


class WooCommerceRefundItem(BaseModel):
    """What to refund of one line of an order."""

    model_config = ConfigDict(extra="forbid")

    item_id: int = Field(ge=1, description="Id in line_items, shipping_lines or fee_lines of the order.")
    quantity: int | None = Field(None, ge=1, description="Units given back. Only for products.")
    amount: float | None = Field(
        None,
        gt=0,
        allow_inf_nan=False,
        description="Amount of the line to refund, without tax. If missing, that of the units, or all of the line.",
    )


def _number(value: float | Decimal) -> str:
    """A number as WooCommerce takes it: text, without an exponent. It keeps the text as it comes, so 20, not 20.0."""
    text = format(Decimal(str(value)), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _changes(**values: Any) -> dict[str, Any]:
    return {name: value for name, value in values.items() if value is not None}


def _some(changes: dict[str, Any]) -> dict[str, Any]:
    if not changes:
        raise ValueError("Nothing to change: give at least one field.")
    return changes


def _ids(values: list[int] | None) -> list[dict[str, int]] | None:
    return [{"id": value} for value in values] if values is not None else None


def _address_parts(address: WooCommerceAddress | None) -> dict[str, Any] | None:
    return (address.model_dump(exclude_none=True) or None) if address is not None else None


def _meta_changes(meta_data: MetaData | None) -> list[dict[str, Any]] | None:
    return [{"key": key, "value": value} for key, value in meta_data.items()] if meta_data else None


def _image(image: WooCommerceImage) -> dict[str, Any]:
    if (image.id is None) == (image.src is None):
        raise ValueError("An image takes either id or src.")
    return image.model_dump(exclude_none=True)


def _attribute(attribute: WooCommerceProductAttribute) -> dict[str, Any]:
    if (attribute.id is None) == (not attribute.name):
        raise ValueError("A product attribute takes either id or name.")
    return attribute.model_dump(exclude_none=True)


def _prices(
    regular_price: float | None, sale_price: float | None, sale_from: str | None, sale_until: str | None, end_sale: bool
) -> dict[str, Any]:
    if end_sale:
        if sale_price is not None or sale_from is not None or sale_until is not None:
            raise ValueError("end_sale takes the sale price and its dates away: do not give them too.")
        return _changes(
            regular_price=_number(regular_price) if regular_price is not None else None,
            sale_price="",
            date_on_sale_from="",
            date_on_sale_to="",
        )
    if regular_price is not None and sale_price is not None and sale_price >= regular_price:
        raise ValueError("sale_price must be lower than regular_price.")
    low, high = _range(sale_from, sale_until)
    return _changes(
        regular_price=_number(regular_price) if regular_price is not None else None,
        sale_price=_number(sale_price) if sale_price is not None else None,
        date_on_sale_from=low.isoformat() if low else None,
        date_on_sale_to=high.isoformat() if high else None,
    )


def _dimensions(length: float | None, width: float | None, height: float | None) -> dict[str, str] | None:
    given = _changes(length=length, width=width, height=height)
    return {name: _number(value) for name, value in given.items()} or None


def _not_saved(sent: dict[str, Any], saved: dict[str, Any]) -> list[str]:
    """What the shop dropped without an error."""
    lost: list[str] = []
    for name, value in sent.items():
        kept = saved.get(name)
        if name in ("categories", "tags", "brands"):
            found = {item.get("id") for item in kept or []}
            gone = [str(item["id"]) for item in value if item["id"] not in found]
            if gone:
                lost.append(f"{name}: {', '.join(gone)}")
        elif name == "attributes":
            if len(kept or []) < len(value):
                lost.append(name)
        elif name in ("regular_price", "sale_price"):
            if (Decimal(value) if value else None) != (Decimal(str(kept)) if kept else None):
                lost.append(name)
        elif name in (
            "date_on_sale_from",
            "date_on_sale_to",
            "external_url",
            "button_text",
            "global_unique_id",
            "shipping_class",
            "tax_class",
            "manage_stock",
            "stock_quantity",
        ) and (kept or "") != (value or ""):
            lost.append(name)
    return lost


def _written(record: dict[str, Any], sent: dict[str, Any], saved: dict[str, Any]) -> dict[str, Any]:
    lost = _not_saved(sent, saved)
    return {**record, "not_saved": lost} if lost else record


_PRODUCT_WRITTEN = (*_PRODUCT_SUMMARY, "images", "attributes")


async def _check_items(shop: _Shop, items: list[WooCommerceOrderItem]) -> None:
    """Refuse products WooCommerce would put in the order wrong: an unknown one is an empty line before 11, and a
    variable one without a variation is sold as if it had none."""
    wanted = sorted({item.product_id for item in items})
    if len(wanted) > _MAX_PAGE:
        raise ValueError(f"An order takes up to {_MAX_PAGE} different products at a time.")
    found, _ = await shop.records(
        "wc/v3/products",
        "the products of the order",
        include=wanted,
        per_page=_MAX_PAGE,
        _fields=("id", "type", "variations"),
    )
    products = {product.get("id"): product for product in found}
    for item in items:
        product = products.get(item.product_id)
        if product is None:
            raise ValueError(f"The shop has no product {item.product_id}. If it is a variation, give its product too.")
        variations = product.get("variations") or []
        if product.get("type") == "variable" and item.variation_id is None:
            shown = ", ".join(map(str, variations[:50]))
            raise ValueError(f"Product {item.product_id} is variable. Give variation_id, one of: {shown}.")
        if item.variation_id is not None and item.variation_id not in variations:
            raise ValueError(f"Product {item.product_id} has no variation {item.variation_id}.")


def _order_items(items: list[WooCommerceOrderItem]) -> list[dict[str, Any]]:
    lines = []
    for item in items:
        line = _changes(product_id=item.product_id, variation_id=item.variation_id, quantity=item.quantity)
        if item.unit_price is not None:
            total = _number(Decimal(str(item.unit_price)) * item.quantity)
            line |= {"subtotal": total, "total": total}
        lines.append(line)
    return lines


async def _check_coupons(shop: _Shop, codes: list[str]) -> None:
    """A coupon the shop does not have is refused after the order was saved without it."""
    for code in codes:
        found, _ = await shop.records("wc/v3/coupons", f"coupon {code!r}", code=code, _fields=("id",))
        if not found:
            raise ValueError(f"The shop has no coupon {code!r}. Nothing was sent.")


def _new_quantities(order: dict[str, Any], changes: list[WooCommerceQuantityChange]) -> list[dict[str, Any]]:
    """WooCommerce takes a new quantity without touching the price of the line, so both go together."""
    lines = {line.get("id"): line for line in order.get("line_items") or []}
    changed = []
    for change in changes:
        line = lines.get(change.item_id)
        if line is None:
            known = ", ".join(map(str, lines)) or "none"
            raise ValueError(f"Order {order.get('id')} has no product line {change.item_id}. It has: {known}.")
        body: dict[str, Any] = {"id": change.item_id, "quantity": change.quantity}
        if change.quantity and line.get("quantity"):
            share = Decimal(change.quantity) / Decimal(str(line["quantity"]))
            body |= {
                name: format((Decimal(str(line.get(name) or 0)) * share).quantize(Decimal("0.0001")), "f")
                for name in ("subtotal", "total")
            }
        changed.append(body)
    return changed


class _Refunded(NamedTuple):
    quantity: int = 0
    amount: Decimal = Decimal(0)
    taxes: dict[str, Decimal] = {}
    """By the id of the rate."""


def _refunded_lines(refunds: list[dict[str, Any]]) -> dict[int, _Refunded]:
    """What earlier refunds gave back of each line of the order."""
    done: dict[int, _Refunded] = {}
    for refund in refunds:
        for line in (line for name in _ORDER_LINES for line in refund.get(name) or []):
            ids = [meta.get("value") for meta in line.get("meta_data") or [] if meta.get("key") == "_refunded_item_id"]
            if ids and str(ids[0]).isdigit():
                before = done.get(int(ids[0]), _Refunded())
                quantity, amount = abs(line.get("quantity") or 0), abs(Decimal(str(line.get("total") or 0)))
                taxes = dict(before.taxes)
                for tax in line.get("taxes") or []:
                    rate = str(tax.get("id"))
                    taxes[rate] = taxes.get(rate, Decimal(0)) + abs(Decimal(str(tax.get("total") or 0)))
                done[int(ids[0])] = _Refunded(before.quantity + quantity, before.amount + amount, taxes)
    return done


def _refund_lines(
    order: dict[str, Any], items: list[WooCommerceRefundItem], done: dict[int, _Refunded]
) -> tuple[list[dict[str, Any]], Decimal]:
    """The lines of a refund, and what they add up to with their taxes."""
    cent = Decimal(1).scaleb(int(Decimal(str(order["total"])).as_tuple().exponent))  # 0.01, or 1 for yen

    def rounded(value: Decimal) -> Decimal:
        return value.quantize(cent, ROUND_HALF_UP)

    products = {line.get("id") for line in order.get("line_items") or []}
    lines = {line.get("id"): line for name in _ORDER_LINES for line in order.get(name) or []}
    refund: list[dict[str, Any]] = []
    total = Decimal(0)
    for item in items:
        line = lines.get(item.item_id)
        if line is None:
            raise ValueError(
                f"Order {order.get('id')} has no line {item.item_id}. It has: {', '.join(map(str, lines))}."
            )
        if item.item_id in {part["id"] for part in refund}:
            raise ValueError(f"Line {item.item_id} is twice in items.")
        whole = Decimal(str(line.get("total") or 0))
        before = done.get(item.item_id, _Refunded())
        left = whole - before.amount
        amount = Decimal(str(item.amount)) if item.amount is not None else None
        body: dict[str, Any] = {"id": item.item_id}
        if item.item_id in products:
            units = int(line.get("quantity") or 0) - before.quantity
            if item.quantity is None and amount is None:
                raise ValueError(f"Line {item.item_id} is a product: give quantity, amount or both.")
            if item.quantity is not None:
                if item.quantity > units:
                    raise ValueError(f"Units left to refund of line {item.item_id}: {units}.")
                body["quantity"] = item.quantity
                if amount is None:
                    share = whole * item.quantity / int(line["quantity"])
                    amount = left if item.quantity == units else min(rounded(share), left)
        elif item.quantity is not None:
            raise ValueError(f"Line {item.item_id} is not a product: give amount instead of quantity.")
        amount = left if amount is None else amount
        if amount < 0 or amount > left:
            raise ValueError(f"Only {left} without tax is left to refund of line {item.item_id}.")
        taxes = []
        for tax in line.get("taxes") or [] if whole else []:
            charged = Decimal(str(tax.get("total") or 0))
            # The shop does not check it: it would record more tax returned than the customer paid.
            tax_left = max(charged - before.taxes.get(str(tax.get("id")), Decimal(0)), Decimal(0))
            taxes.append({"id": tax.get("id"), "refund_total": rounded(min(charged * amount / whole, tax_left))})
        total += amount + sum((tax["refund_total"] for tax in taxes), Decimal(0))
        body["refund_total"] = float(amount)
        body["refund_tax"] = [{"id": tax["id"], "refund_total": float(tax["refund_total"])} for tax in taxes]
        refund.append(body)
    return refund, total


def _editable(order: dict[str, Any]) -> bool:
    return bool(order.get("is_editable", order.get("status") in ("pending", "on-hold")))


async def _check_buyer(shop: _Shop, customer_id: int) -> None:
    customer = await shop.record(f"wc/v3/customers/{customer_id}", f"customer {customer_id}", _fields=("id", "role"))
    if customer.get("role") not in _BUYER_ROLES:
        raise ValueError(
            f"User {customer_id} is not a customer but has the role {customer.get('role')!r}. This tool does not "
            "change the accounts of the people who run the shop."
        )


# ---------------------------------------------------------------------------
# Reports and settings
# ---------------------------------------------------------------------------


def _rounded(values: Any) -> dict[str, Any]:
    """The figures of a report. WooCommerce adds them up as floats: 5.3e-15 is zero."""
    return {
        name: round(value, 4) + 0.0 if isinstance(value, float) else value
        for name, value in (values or {}).items()
        if name != "segments"
    }


async def _freshness(shop: _Shop) -> dict[str, Any]:
    """Until when the reports have data. New shops add their orders in batches, every several hours."""
    try:
        status = await shop.record("wc-analytics/imports/status", "the state of the reports")
    except WooCommerceError as exc:
        if exc.code != "rest_no_route" and exc.status not in (401, 403):
            raise
        return {"mode": "immediate"} if exc.code == "rest_no_route" else {"mode": "unknown"}
    return _only(status, ("mode",)) | (
        _only(status, ("last_processed_date", "next_scheduled")) if status.get("mode") == "scheduled" else {}
    )


async def _report(shop: _Shop, route: str, what: str, **params: Any) -> _Answer:
    try:
        return await shop.get(route, what, **params)
    except WooCommerceError as exc:
        if exc.code != "rest_no_route":
            raise
        raise WooCommerceError(
            "The shop has no sales reports: Analytics is turned off in WooCommerce > Settings > Advanced > Features, "
            "or WooCommerce is older than 4.0.",
            status=exc.status,
            code=exc.code,
        ) from None


async def _settings(shop: _Shop, group: str) -> dict[str, Any]:
    """A group of settings, by name without the ``woocommerce_`` in front."""
    settings, _ = await shop.records(f"wc/v3/settings/{group}", f"the {group} settings", _fields=("id", "value"))
    return {str(setting.get("id")).removeprefix("woocommerce_"): setting.get("value") for setting in settings}


async def _general(shop: _Shop) -> dict[str, Any]:
    site = await shop.record("", "the site", _fields=("name", "url", "timezone_string", "gmt_offset"))
    status = await shop.record("wc/v3/system_status", "the version of WooCommerce", _fields=("environment.version",))
    general, products, tax = [await _settings(shop, group) for group in ("general", "products", "tax")]
    country, _, state = str(general.get("default_country") or "").partition(":")
    return {
        "name": site.get("name"),
        "url": site.get("url"),
        "timezone": site.get("timezone_string") or f"UTC{float(site.get('gmt_offset') or 0):+g}",
        "woocommerce_version": (status.get("environment") or {}).get("version"),
        "currency": general.get("currency"),
        "price_decimals": general.get("price_num_decimals"),
        "address": {
            "address_1": general.get("store_address"),
            "address_2": general.get("store_address_2"),
            "city": general.get("store_city"),
            "postcode": general.get("store_postcode"),
            "state": state,
            "country": country,
        },
        "coupons_enabled": general.get("enable_coupons") == "yes",
        "taxes_enabled": general.get("calc_taxes") == "yes",
        "prices_include_tax": tax.get("prices_include_tax") == "yes",
        "stock_management_enabled": products.get("manage_stock") == "yes",
        "low_stock_threshold": products.get("notify_low_stock_amount"),
        "reviews_enabled": products.get("enable_reviews") == "yes",
        "weight_unit": products.get("weight_unit"),
        "dimension_unit": products.get("dimension_unit"),
    }


def _shipping_method(method: dict[str, Any]) -> dict[str, Any]:
    kind = str(method.get("method_id"))
    known = _SHIPPING_SETTINGS.get(kind, ())
    settings = {
        name: setting.get("value")
        for name, setting in (method.get("settings") or {}).items()
        if isinstance(setting, dict) and (name in known or (kind == "flat_rate" and name.startswith("class_cost_")))
    }
    return {
        "id": method.get("instance_id"),
        "method_id": kind,
        "title": method.get("title"),
        "enabled": method.get("enabled"),
        **({"settings": settings} if known else {}),
    }


async def _shipping(shop: _Shop) -> dict[str, Any]:
    zones, _ = await shop.records("wc/v3/shipping/zones", "the shipping zones")
    shown = []
    for zone in zones[:_MAX_ZONES]:
        route, name = f"wc/v3/shipping/zones/{zone.get('id')}", zone.get("name")
        locations, _ = await shop.records(f"{route}/locations", f"the places of zone {name!r}")
        methods, _ = await shop.records(f"{route}/methods", f"the methods of zone {name!r}")
        shown.append(
            {
                "id": zone.get("id"),
                "name": name,
                "locations": [_only(location, ("type", "code")) for location in locations],
                "methods": [_shipping_method(method) for method in methods],
            }
        )
    return {"zones": shown, "total": len(zones)}


async def _taxes(shop: _Shop) -> dict[str, Any]:
    classes, _ = await shop.records("wc/v3/taxes/classes", "the tax classes")
    rates, answer = await shop.records("wc/v3/taxes", "the tax rates", per_page=_MAX_PAGE)
    return {
        "classes": [_only(tax_class, ("slug", "name")) for tax_class in classes],
        "rates": [_only(rate, _TAX_RATE_FIELDS) for rate in rates],
        "total": answer.total,
    }


async def _payment_methods(shop: _Shop) -> list[dict[str, Any]]:
    # Their settings hold the keys of the payment providers: they are neither asked for nor returned.
    fields = ("id", "title", "enabled", "method_title", "method_supports")
    gateways, _ = await shop.records("wc/v3/payment_gateways", "the payment methods", _fields=fields)
    return [
        {
            **_only(gateway, ("id", "title", "enabled", "method_title")),
            "can_refund": "refunds" in (gateway.get("method_supports") or []),
        }
        for gateway in gateways
    ]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _limit() -> Any:
    return Field(20, ge=1, le=_MAX_PAGE, description="Records per page.")


def _page_number() -> Any:
    return Field(1, ge=1, description="Page to return. Pass next_page from the previous one.")


def _identifier(what: str) -> Any:
    return Field(..., ge=1, description=f"Id of the {what}.")


def _day(what: str) -> Any:
    return Field(None, description=f"{what}, as YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS in the shop's time zone.")


def _price(description: str) -> Any:
    return Field(None, ge=0, allow_inf_nan=False, description=description)


def _measure(description: str) -> Any:
    return Field(None, ge=0, allow_inf_nan=False, description=f"{description}, in the shop's unit.")


def _custom_fields() -> Any:
    return Field(
        None,
        description="Custom fields (meta_data) by name. The ones not named stay; null removes one.",
    )


def _with_custom_fields() -> Any:
    return Field(False, description="Also return its custom fields (meta_data), where plugins keep their own data.")


class _WooCommerceTool(Tool):
    """Connection fields shared by every WooCommerce tool."""

    integration: Annotated[str, Integration("woocommerce")] | None = None
    consumer_key: SecretStr | None = None
    consumer_secret: SecretStr | None = None
    shop_url: str | None = None
    query_string_auth: bool = False
    """Send the key in the address instead of a header, for servers that drop ``Authorization``. Their access log
    will hold it."""

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {
            **super().get_config(),
            **self._annotate_config(
                {
                    "integration": self.integration,
                    "consumer_key": self.consumer_key,
                    "consumer_secret": self.consumer_secret,
                    "shop_url": self.shop_url,
                    "query_string_auth": self.query_string_auth,
                }
            ),
        }


class _WooCommerceReadTool(_WooCommerceTool):
    """A tool that only sends GET requests."""

    read_only: bool = True


class WooCommerceGetStore(_WooCommerceReadTool):
    name: str = "woocommerce_get_store"
    description: str | None = (
        "Get the settings of the WooCommerce shop: name, currency, time zone, units, whether prices include tax. "
        "On request, also its shipping zones and costs, tax rates or payment methods."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_store(
            include: list[Literal["shipping", "taxes", "payment_methods"]] | None = Field(
                None, description="What else to return."
            ),
        ) -> Any:
            readers = {"shipping": _shipping, "taxes": _taxes, "payment_methods": _payment_methods}
            async with await _open(self) as shop:
                store = await _general(shop)
                for name in dict.fromkeys(include or []):
                    store[name] = await readers[name](shop)
                return store

        super().__init__(handler=_get_store, **kwargs)


class WooCommerceListProducts(_WooCommerceReadTool):
    name: str = "woocommerce_list_products"
    description: str | None = (
        "Find products in the WooCommerce shop by text, SKU, category, price or stock. Returns their prices and "
        "stock; woocommerce_get_product has the rest. The total says how many match."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_products(
            search: str | None = Field(None, description="Text in the name or the descriptions."),
            sku: str | None = Field(
                None, description="Exact SKU, or several separated by commas. It also finds variations."
            ),
            status: Literal["any", "publish", "draft", "pending", "private", "future", "trash"] = Field(
                "any", description="'publish' is on sale. 'any' leaves the trash out."
            ),
            type: Literal["simple", "variable", "grouped", "external"] | None = Field(None, description="Type."),
            category_id: int | None = Field(None, ge=1, description="In this category or one under it."),
            tag_id: int | None = Field(None, ge=1, description="With this tag."),
            stock_status: StockStatus | None = Field(None, description="Availability."),
            on_sale: bool | None = Field(None, description="With a reduced price now, or without."),
            featured: bool | None = Field(None, description="Marked as featured, or not."),
            min_price: float | None = _price("Lowest price."),
            max_price: float | None = _price("Highest price."),
            modified_from: str | None = _day("Changed since"),
            order_by: Literal["date", "modified", "id", "title", "price", "popularity", "rating"] = Field(
                "date", description="'popularity' is units sold."
            ),
            order: Literal["asc", "desc"] = Field("desc", description="Direction of order_by."),
            limit: int = _limit(),
            page: int = _page_number(),
        ) -> Any:
            if min_price is not None and max_price is not None and min_price > max_price:
                raise ValueError("min_price is higher than max_price.")
            async with await _open(self) as shop:
                records, answer = await shop.records(
                    "wc/v3/products",
                    "products",
                    search=search,
                    sku=sku,
                    status=status,
                    type=type,
                    category=category_id,
                    tag=tag_id,
                    stock_status=stock_status,
                    on_sale=on_sale,
                    featured=featured,
                    min_price=min_price,
                    max_price=max_price,
                    modified_after=_between(modified_from, None)[0],
                    orderby=order_by,
                    order=order,
                    per_page=limit,
                    page=page,
                    _fields=_PRODUCT_SUMMARY,
                )
            items = [_product(record, _PRODUCT_SUMMARY) for record in records]
            return _page(items, answer, page, limit, len(records))

        super().__init__(handler=_list_products, **kwargs)


class WooCommerceGetProduct(_WooCommerceReadTool):
    name: str = "woocommerce_get_product"
    description: str | None = (
        "Get everything about a WooCommerce product: texts, prices, stock, images, attributes, categories and the ids "
        "of its variations."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_product(
            product_id: int = _identifier("product"), include_custom_fields: bool = _with_custom_fields()
        ) -> Any:
            fields = (*_PRODUCT_FIELDS, "meta_data") if include_custom_fields else _PRODUCT_FIELDS
            async with await _open(self) as shop:
                record = await shop.record(f"wc/v3/products/{product_id}", f"product {product_id}", _fields=fields)
            extra = {"custom_fields": _meta_data(record)} if include_custom_fields else {}
            return _product(record) | extra

        super().__init__(handler=_get_product, **kwargs)


class WooCommerceListVariations(_WooCommerceReadTool):
    name: str = "woocommerce_list_variations"
    description: str | None = (
        "List the variations of a variable WooCommerce product, such as its sizes, with the price and stock of each. "
        "manage_stock 'parent' means it shares the stock of the product."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_variations(
            product_id: int = _identifier("variable product"),
            stock_status: StockStatus | None = Field(None, description="Availability."),
            limit: int = _limit(),
            page: int = _page_number(),
        ) -> Any:
            async with await _open(self) as shop:
                await _parent_product(shop, product_id)
                records, answer = await shop.records(
                    f"wc/v3/products/{product_id}/variations",
                    f"the variations of product {product_id}",
                    stock_status=stock_status,
                    orderby="id",
                    order="asc",
                    per_page=limit,
                    page=page,
                    _fields=_VARIATION_FIELDS,
                )
            return _page([_variation(record) for record in records], answer, page, limit, len(records))

        super().__init__(handler=_list_variations, **kwargs)


def _term_route(kind: TermKind, attribute_id: int | None) -> str:
    if (kind == "attribute_value") != (attribute_id is not None):
        raise ValueError("attribute_id goes with kind 'attribute_value', and only with it.")
    return _TERM_ROUTES[kind].format(attribute_id=attribute_id)


def _term_kind() -> Any:
    return Field(
        ...,
        description="'attribute' is a global attribute such as Size, and 'attribute_value' one of its values. "
        "'brand' needs a recent WooCommerce.",
    )


def _attribute_id() -> Any:
    return Field(None, ge=1, description="Attribute the values belong to. Only with kind 'attribute_value'.")


class WooCommerceListTerms(_WooCommerceReadTool):
    name: str = "woocommerce_list_terms"
    description: str | None = (
        "List what WooCommerce classifies products with: categories, tags, brands, shipping classes, global attributes "
        "or the values of one. Gives the ids other tools ask for."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_terms(
            kind: TermKind = _term_kind(),
            attribute_id: int | None = _attribute_id(),
            search: str | None = Field(None, description="Text in the name. Not for attributes."),
            parent_id: int | None = Field(
                None, ge=0, description="Only the ones right under this category or brand. 0 for the top ones."
            ),
            limit: int = _limit(),
            page: int = _page_number(),
        ) -> Any:
            route = _term_route(kind, attribute_id)
            if parent_id is not None and kind not in ("category", "brand"):
                raise ValueError("Only categories and brands go under another one.")
            if kind == "attribute":
                if search is not None:
                    raise ValueError("WooCommerce cannot search attributes. List them all.")
                async with await _open(self) as shop:
                    records, _ = await shop.records(route, "the attributes")
                # They always come all at once.
                terms = [_only(record, _TERM_FIELDS) for record in records]
                pages = -(-len(terms) // limit)
                shown = terms[(page - 1) * limit : page * limit]
                return _page(shown, _Answer(None, len(terms), pages), page, limit, len(shown))
            async with await _open(self) as shop:
                records, answer = await shop.records(
                    route,
                    f"the list of {kind}",
                    search=search,
                    parent=parent_id,
                    orderby="name",
                    order="asc",
                    per_page=limit,
                    page=page,
                    _fields=_TERM_FIELDS,
                )
            return _page([_only(record, _TERM_FIELDS) for record in records], answer, page, limit, len(records))

        super().__init__(handler=_list_terms, **kwargs)


class WooCommerceListOrders(_WooCommerceReadTool):
    name: str = "woocommerce_list_orders"
    description: str | None = (
        "Find orders in the WooCommerce shop by status, customer, product or date. Returns who bought, the total and "
        "the status; woocommerce_get_order has the products and addresses. The total says how many match."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_orders(
            status: list[Annotated[str, Field(pattern=_SLUG)]] | None = Field(
                None,
                description="pending, processing, on-hold, completed, cancelled, refunded, failed, trash, or one a "
                "plugin adds. By default, all but the trash.",
            ),
            search: str | None = Field(
                None, description="Order number, or the customer's name or email. It also finds guests' orders."
            ),
            customer_id: int | None = Field(None, ge=1, description="Orders of this customer account."),
            product_id: int | None = Field(None, ge=1, description="Orders with this product."),
            created_from: str | None = _day("Placed since"),
            created_until: str | None = _day("Placed until, that day included"),
            modified_from: str | None = _day("Changed since"),
            order_by: Literal["date", "modified", "id"] = Field("date", description="'date' is when it was placed."),
            order: Literal["asc", "desc"] = Field("desc", description="Direction of order_by."),
            limit: int = _limit(),
            page: int = _page_number(),
        ) -> Any:
            after, before = _between(created_from, created_until)
            async with await _open(self) as shop:
                records, answer = await shop.records(
                    "wc/v3/orders",
                    "orders",
                    status=status or None,
                    search=search,
                    customer=customer_id,
                    product=product_id,
                    after=after,
                    before=before,
                    modified_after=_between(modified_from, None)[0],
                    orderby=order_by,
                    order=order,
                    per_page=limit,
                    page=page,
                    _fields=(*_ORDER_SUMMARY, "billing", "line_items"),
                )
            return _page([_order_summary(record) for record in records], answer, page, limit, len(records))

        super().__init__(handler=_list_orders, **kwargs)


class WooCommerceGetOrder(_WooCommerceReadTool):
    name: str = "woocommerce_get_order"
    description: str | None = (
        "Get a WooCommerce order: products, amounts, addresses and status. On request, also its notes, the detail of "
        "its refunds, its custom fields or the link where the customer can pay it."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_order(
            order_id: int = Field(..., ge=1, description="Id of the order. With some plugins it is not its number."),
            include: list[Literal["notes", "refunds", "custom_fields", "payment_link"]] | None = Field(
                None,
                description="What else to return. 'payment_link' only exists while the order is unpaid, and lets "
                "whoever has it see and pay the order.",
            ),
        ) -> Any:
            asked = set(include or [])
            route, what = f"wc/v3/orders/{order_id}", f"order {order_id}"
            wanted = {"custom_fields": "meta_data", "payment_link": "payment_url"}
            fields = (*_ORDER_FIELDS, *(field for name, field in wanted.items() if name in asked))
            async with await _open(self) as shop:
                record = await shop.record(route, what, _fields=fields)
                order = _order(record)
                if "notes" in asked:
                    notes, _ = await shop.records(f"{route}/notes", f"the notes of {what}", per_page=_MAX_PAGE)
                    order["notes"] = [_only(note, _NOTE_FIELDS) for note in notes]
                if "refunds" in asked:
                    refunds, _ = await shop.records(f"{route}/refunds", f"the refunds of {what}", per_page=_MAX_PAGE)
                    order["refunds"] = [_refund(refund) for refund in refunds]
            if "custom_fields" in asked:
                order["custom_fields"] = _meta_data(record)
            if "payment_link" in asked:
                order["payment_link"] = record.get("payment_url") if record.get("needs_payment") else None
            return order

        super().__init__(handler=_get_order, **kwargs)


def _refund(record: dict[str, Any]) -> dict[str, Any]:
    refund = _only(record, ("id", "date_created", "amount", "reason", "refunded_payment"))
    for name in _ORDER_LINES:
        refund[name] = [
            _only(line, ("name", "method_title", "product_id", "variation_id", "quantity", "total", "total_tax"))
            for line in record.get(name) or []
        ]
    return refund


class WooCommerceListCustomers(_WooCommerceReadTool):
    name: str = "woocommerce_list_customers"
    description: str | None = (
        "Find customer accounts in the WooCommerce shop, with their addresses. People who bought as guests have no "
        "account: find those with woocommerce_list_orders."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_customers(
            email: str | None = Field(None, description="Exact email."),
            search: str | None = Field(
                None, description="Text in the email, the user name or the public name. Not in the address."
            ),
            customer_ids: list[int] | None = Field(None, max_length=_MAX_PAGE, description="Only these accounts."),
            role: Annotated[str, Field(pattern=_SLUG)] = Field(
                "customer", description="Role in WordPress. 'all' also returns the people who run the shop."
            ),
            order_by: Literal["registered_date", "name", "id"] = Field("registered_date", description="Order."),
            order: Literal["asc", "desc"] = Field("desc", description="Direction of order_by."),
            limit: int = _limit(),
            page: int = _page_number(),
        ) -> Any:
            async with await _open(self) as shop:
                records, answer = await shop.records(
                    "wc/v3/customers",
                    "customers",
                    email=email,
                    search=search,
                    include=customer_ids or None,
                    role=role,
                    orderby=order_by,
                    order=order,
                    per_page=limit,
                    page=page,
                    _fields=_CUSTOMER_FIELDS,
                )
            return _page([_only(record, _CUSTOMER_FIELDS) for record in records], answer, page, limit, len(records))

        super().__init__(handler=_list_customers, **kwargs)


class WooCommerceListCoupons(_WooCommerceReadTool):
    name: str = "woocommerce_list_coupons"
    description: str | None = "List the discount coupons of the WooCommerce shop: amount, limits, expiry and uses."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_coupons(
            code: str | None = Field(None, description="Exact code, in any case."),
            search: str | None = Field(None, description="Text in the code or the description."),
            limit: int = _limit(),
            page: int = _page_number(),
        ) -> Any:
            async with await _open(self) as shop:
                records, answer = await shop.records(
                    "wc/v3/coupons",
                    "coupons",
                    code=code,
                    search=search,
                    per_page=limit,
                    page=page,
                    _fields=_COUPON_FIELDS,
                )
            return _page([_only(record, _COUPON_FIELDS) for record in records], answer, page, limit, len(records))

        super().__init__(handler=_list_coupons, **kwargs)


class WooCommerceListReviews(_WooCommerceReadTool):
    name: str = "woocommerce_list_reviews"
    description: str | None = "List the reviews customers wrote about the products of the WooCommerce shop."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_reviews(
            status: Literal["all", "approved", "hold", "spam", "trash"] = Field(
                "all", description="'hold' waits for approval. 'all' leaves spam and trash out."
            ),
            product_id: int | None = Field(None, ge=1, description="Reviews of this product."),
            created_from: str | None = _day("Written since"),
            created_until: str | None = _day("Written until, that day included"),
            limit: int = _limit(),
            page: int = _page_number(),
        ) -> Any:
            after, before = _between(created_from, created_until)
            async with await _open(self) as shop:
                records, answer = await shop.records(
                    "wc/v3/products/reviews",
                    "reviews",
                    status=status,
                    product=product_id,
                    after=after,
                    before=before,
                    per_page=limit,
                    page=page,
                    _fields=_REVIEW_FIELDS,
                )
            return _page([_only(record, _REVIEW_FIELDS) for record in records], answer, page, limit, len(records))

        super().__init__(handler=_list_reviews, **kwargs)


def _report_day(what: str) -> Any:
    return Field(..., description=f"{what}, as YYYY-MM-DD in the shop's time zone.")


class WooCommerceGetSalesReport(_WooCommerceReadTool):
    name: str = "woocommerce_get_sales_report"
    description: str | None = (
        "Get the sales of the WooCommerce shop between two dates: orders, units, gross and net revenue, refunds, "
        "coupons, taxes and shipping, in total and by day, week, month, quarter or year. An order counts on the day it "
        "was paid, unless the shop set another date in Analytics; pending, failed and cancelled ones do not count. "
        "'updates' says until when the figures are complete."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_sales_report(
            from_date: str = _report_day("First day"),
            to_date: str = _report_day("Last day, included"),
            interval: Literal["day", "week", "month", "quarter", "year"] = Field("month", description="Breakdown."),
            limit: int = Field(31, ge=1, le=_MAX_PAGE, description="Intervals per page."),
            page: int = _page_number(),
        ) -> Any:
            low, high = _range(from_date, to_date)
            async with await _open(self) as shop:
                answer = await _report(
                    shop,
                    "wc-analytics/reports/revenue/stats",
                    "the sales report",
                    after=low.isoformat() if low else None,
                    before=high.isoformat() if high else None,
                    interval=interval,
                    orderby="date",
                    order="asc",
                    per_page=limit,
                    page=page,
                )
                updates = await _freshness(shop)
            report = answer.content if isinstance(answer.content, dict) else {}
            intervals = report.get("intervals") or []
            rows = [
                {"from": row.get("date_start"), "to": row.get("date_end"), **_rounded(row.get("subtotals"))}
                for row in intervals
            ]
            return {
                "totals": _rounded(report.get("totals")),
                "intervals": _page(rows, answer, page, limit, len(intervals)),
                "updates": updates,
            }

        super().__init__(handler=_get_sales_report, **kwargs)


class WooCommerceListProductSales(_WooCommerceReadTool):
    name: str = "woocommerce_list_product_sales"
    description: str | None = (
        "List how much each product of the WooCommerce shop sold between two dates, best sellers first. An order counts "
        "on the day it was placed; pending, failed and cancelled ones do not count. 'updates' says until when the "
        "figures are complete."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_product_sales(
            from_date: str = _report_day("First day"),
            to_date: str = _report_day("Last day, included"),
            order_by: Literal["items_sold", "net_revenue", "orders_count"] = Field(
                "items_sold", description="Measure to rank by."
            ),
            order: Literal["asc", "desc"] = Field("desc", description="Direction of order_by."),
            limit: int = _limit(),
            page: int = _page_number(),
        ) -> Any:
            low, high = _range(from_date, to_date)
            async with await _open(self) as shop:
                answer = await _report(
                    shop,
                    "wc-analytics/reports/products",
                    "the sales by product",
                    after=low.isoformat() if low else None,
                    before=high.isoformat() if high else None,
                    orderby=order_by,
                    order=order,
                    extended_info=True,
                    per_page=limit,
                    page=page,
                )
                updates = await _freshness(shop)
            rows = answer.content if isinstance(answer.content, list) else []
            items = [
                {
                    "product_id": row.get("product_id"),
                    **_only(row.get("extended_info"), ("name", "sku")),
                    **_rounded(_only(row, ("items_sold", "net_revenue", "orders_count"))),
                }
                for row in rows
            ]
            return _page(items, answer, page, limit, len(rows)) | {"updates": updates}

        super().__init__(handler=_list_product_sales, **kwargs)


class WooCommerceCreateProduct(_WooCommerceTool):
    name: str = "woocommerce_create_product"
    description: str | None = (
        "Create a product in the WooCommerce shop, as a draft unless status says otherwise. For one with sizes or "
        "colours use type 'variable' with attributes marked as variation, then woocommerce_create_variation. "
        "not_saved lists what the shop did not take."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_product(
            name: str = Field(..., min_length=1, description="Name."),
            type: Literal["simple", "variable", "grouped", "external"] = Field(
                "simple", description="'external' is sold on another site and 'grouped' shows several products."
            ),
            status: Literal["draft", "publish", "pending", "private"] = Field(
                "draft", description="'publish' puts it on sale right away."
            ),
            regular_price: float | None = _price("Price, with or without tax as the shop sets them."),
            sale_price: float | None = _price("Reduced price."),
            sale_from: str | None = _day("Start of the reduced price"),
            sale_until: str | None = _day("End of the reduced price, that day included"),
            description: str | None = Field(None, description="Long description, in HTML."),
            short_description: str | None = Field(None, description="Summary next to the price, in HTML."),
            sku: str | None = Field(None, description="Stock code. It has to be unique."),
            barcode: str | None = Field(None, description="GTIN, UPC, EAN or ISBN. Needs a recent WooCommerce."),
            stock_quantity: int | None = Field(None, ge=0, description="Units available. The shop then counts them."),
            category_ids: list[int] | None = Field(None, description="Categories."),
            tag_ids: list[int] | None = Field(None, description="Tags."),
            brand_ids: list[int] | None = Field(None, description="Brands."),
            images: list[WooCommerceImage] | None = Field(None, description="Images. The first is the main one."),
            attributes: list[WooCommerceProductAttribute] | None = Field(None, description="Attributes."),
            weight: float | None = _measure("Weight"),
            length: float | None = _measure("Length"),
            width: float | None = _measure("Width"),
            height: float | None = _measure("Height"),
            tax_class: str | None = Field(None, description="Slug of a tax class, or 'standard'."),
            shipping_class: str | None = Field(None, description="Slug of a shipping class."),
            external_url: str | None = Field(
                None, pattern=r"^https?://", description="Where it is sold. Only for type 'external'."
            ),
            grouped_product_ids: list[int] | None = Field(None, description="Products of a 'grouped' one."),
            custom_fields: MetaData | None = _custom_fields(),
        ) -> Any:
            if type in ("variable", "grouped") and (regular_price is not None or sale_price is not None):
                whose = "its variations" if type == "variable" else "the products it groups"
                raise ValueError(f"A {type} product has no price of its own: it has the prices of {whose}.")
            if type in ("grouped", "external") and stock_quantity is not None:
                raise ValueError(f"WooCommerce keeps no stock of {type} products.")
            if external_url is not None and type != "external":
                raise ValueError("external_url is only for type 'external'.")
            if grouped_product_ids is not None and type != "grouped":
                raise ValueError("grouped_product_ids is only for type 'grouped'.")
            body = _changes(
                name=name,
                type=type,
                status=status,
                **_prices(regular_price, sale_price, sale_from, sale_until, False),
                description=description,
                short_description=short_description,
                sku=sku,
                global_unique_id=barcode,
                manage_stock=True if stock_quantity is not None else None,
                stock_quantity=stock_quantity,
                categories=_ids(category_ids),
                tags=_ids(tag_ids),
                brands=_ids(brand_ids),
                images=[_image(image) for image in images] if images is not None else None,
                attributes=[_attribute(attribute) for attribute in attributes] if attributes is not None else None,
                weight=_number(weight) if weight is not None else None,
                dimensions=_dimensions(length, width, height),
                tax_class=("" if tax_class == "standard" else tax_class),
                shipping_class=shipping_class,
                external_url=external_url,
                grouped_products=grouped_product_ids,
                meta_data=_meta_changes(custom_fields),
            )
            async with await _open(self) as shop:
                saved = await shop.write("POST", "wc/v3/products", f"creating product {name!r}", body)
            return _written(_product(saved, _PRODUCT_WRITTEN), body, saved)

        super().__init__(handler=_create_product, **kwargs)


class WooCommerceUpdateProduct(_WooCommerceTool):
    name: str = "woocommerce_update_product"
    description: str | None = (
        "Change a WooCommerce product. Fields left out keep their value, but a list replaces the whole one: to add a "
        "category, tag, image or attribute, read the product and send the ones it has too. Stock is changed with "
        "woocommerce_update_stock and variations with woocommerce_update_variation. not_saved lists what the shop "
        "did not take."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_product(
            product_id: int = _identifier("product"),
            name: str | None = Field(None, min_length=1, description="Name."),
            status: Literal["draft", "publish", "pending", "private"] | None = Field(
                None, description="'publish' puts it on sale and 'draft' takes it off."
            ),
            regular_price: float | None = _price("Price, with or without tax as the shop sets them."),
            sale_price: float | None = _price("Reduced price."),
            sale_from: str | None = _day("Start of the reduced price"),
            sale_until: str | None = _day("End of the reduced price, that day included"),
            end_sale: bool = Field(False, description="Take the reduced price and its dates away."),
            description: str | None = Field(None, description="Long description, in HTML."),
            short_description: str | None = Field(None, description="Summary next to the price, in HTML."),
            sku: str | None = Field(None, description="Stock code. It has to be unique."),
            barcode: str | None = Field(None, description="GTIN, UPC, EAN or ISBN. Needs a recent WooCommerce."),
            category_ids: list[int] | None = Field(None, description="All its categories. Replaces the current ones."),
            tag_ids: list[int] | None = Field(None, description="All its tags. Replaces the current ones."),
            brand_ids: list[int] | None = Field(None, description="All its brands. Replaces the current ones."),
            images: list[WooCommerceImage] | None = Field(
                None,
                description="All its images, the main one first. Replaces the current ones: keep those by their id.",
            ),
            attributes: list[WooCommerceProductAttribute] | None = Field(
                None,
                description="All its attributes. Replaces the current ones: without one that its variations use, "
                "they stop being told apart.",
            ),
            featured: bool | None = Field(None, description="Mark it as featured."),
            catalog_visibility: Literal["visible", "catalog", "search", "hidden"] | None = Field(
                None, description="Where the shop shows it."
            ),
            weight: float | None = _measure("Weight"),
            length: float | None = _measure("Length"),
            width: float | None = _measure("Width"),
            height: float | None = _measure("Height"),
            tax_class: str | None = Field(None, description="Slug of a tax class, or 'standard'."),
            shipping_class: str | None = Field(None, description="Slug of a shipping class."),
            upsell_ids: list[int] | None = Field(None, description="All the better products it suggests instead."),
            cross_sell_ids: list[int] | None = Field(None, description="All the products suggested in the cart."),
            custom_fields: MetaData | None = _custom_fields(),
        ) -> Any:
            body = _some(
                _changes(
                    name=name,
                    status=status,
                    **_prices(regular_price, sale_price, sale_from, sale_until, end_sale),
                    description=description,
                    short_description=short_description,
                    sku=sku,
                    global_unique_id=barcode,
                    categories=_ids(category_ids),
                    tags=_ids(tag_ids),
                    brands=_ids(brand_ids),
                    images=[_image(image) for image in images] if images is not None else None,
                    attributes=[_attribute(attribute) for attribute in attributes] if attributes is not None else None,
                    featured=featured,
                    catalog_visibility=catalog_visibility,
                    weight=_number(weight) if weight is not None else None,
                    dimensions=_dimensions(length, width, height),
                    tax_class=("" if tax_class == "standard" else tax_class),
                    shipping_class=shipping_class,
                    upsell_ids=upsell_ids,
                    cross_sell_ids=cross_sell_ids,
                    meta_data=_meta_changes(custom_fields),
                )
            )
            async with await _open(self) as shop:
                saved = await shop.write("PUT", f"wc/v3/products/{product_id}", f"updating product {product_id}", body)
            return _written(_product(saved, _PRODUCT_WRITTEN), body, saved)

        super().__init__(handler=_update_product, **kwargs)


class WooCommerceCreateVariation(_WooCommerceTool):
    name: str = "woocommerce_create_variation"
    description: str | None = (
        "Add a variation, such as a size, to a variable WooCommerce product. Its options have to be among the values "
        "of the product's attributes marked as variation. not_saved lists what the shop did not take."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_variation(
            product_id: int = _identifier("variable product"),
            options: list[WooCommerceOption] = Field(
                ..., min_length=1, description="Its value for each attribute. One left out means any value."
            ),
            regular_price: float = Field(..., ge=0, allow_inf_nan=False, description="Price."),
            sale_price: float | None = _price("Reduced price."),
            sku: str | None = Field(None, description="Stock code. It has to be unique."),
            barcode: str | None = Field(None, description="GTIN, UPC, EAN or ISBN. Needs a recent WooCommerce."),
            stock_quantity: int | None = Field(
                None, ge=0, description="Units available of this variation alone. The shop then counts them."
            ),
            description: str | None = Field(None, description="Description, in HTML."),
            image: WooCommerceImage | None = Field(None, description="Image."),
            weight: float | None = _measure("Weight"),
            enabled: bool = Field(True, description="Let customers buy it."),
            custom_fields: MetaData | None = _custom_fields(),
        ) -> Any:
            async with await _open(self) as shop:
                product = await _parent_product(shop, product_id, "attributes")
                body = _changes(
                    attributes=_variation_options(product, options),
                    **_prices(regular_price, sale_price, None, None, False),
                    sku=sku,
                    global_unique_id=barcode,
                    manage_stock=True if stock_quantity is not None else None,
                    stock_quantity=stock_quantity,
                    description=description,
                    image=_image(image) if image is not None else None,
                    weight=_number(weight) if weight is not None else None,
                    status="publish" if enabled else "private",
                    meta_data=_meta_changes(custom_fields),
                )
                what = f"adding a variation to product {product_id}"
                saved = await shop.write("POST", f"wc/v3/products/{product_id}/variations", what, body)
            return _written({"product_id": product_id, **_variation(saved)}, body, saved)

        super().__init__(handler=_create_variation, **kwargs)


def _variation_options(product: dict[str, Any], options: list[WooCommerceOption]) -> list[dict[str, Any]]:
    """The options as WooCommerce takes them. It ignores an attribute the product does not use for variations, and
    sells a value the product does not have as one nobody can choose."""
    usable = {
        str(attribute.get("name")).casefold(): attribute
        for attribute in product.get("attributes") or []
        if attribute.get("variation")
    }
    chosen: dict[str, dict[str, Any]] = {}
    for option in options:
        name = option.attribute.strip().casefold()
        attribute = usable.get(name)
        if attribute is None:
            known = ", ".join(str(attribute.get("name")) for attribute in usable.values()) or "none"
            raise ValueError(f"The product has no attribute {option.attribute!r} for variations. It has: {known}.")
        if name in chosen:
            raise ValueError(f"{option.attribute!r} is twice in options.")
        values = {str(value).casefold(): value for value in attribute.get("options") or []}
        value = values.get(option.value.strip().casefold())
        if value is None:
            raise ValueError(
                f"{option.value!r} is not a value of {attribute.get('name')} in the product. "
                f"It has: {', '.join(map(str, values.values()))}."
            )
        by = {"id": attribute["id"]} if attribute.get("id") else {"name": attribute.get("name")}
        chosen[name] = {**by, "option": value}
    return list(chosen.values())


class WooCommerceUpdateVariation(_WooCommerceTool):
    name: str = "woocommerce_update_variation"
    description: str | None = (
        "Change the price, SKU, image or availability of a variation of a WooCommerce product. Fields left out keep "
        "their value. Stock is changed with woocommerce_update_stock. not_saved lists what the shop did not take."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_variation(
            product_id: int = _identifier("product it belongs to"),
            variation_id: int = _identifier("variation"),
            regular_price: float | None = _price("Price."),
            sale_price: float | None = _price("Reduced price."),
            sale_from: str | None = _day("Start of the reduced price"),
            sale_until: str | None = _day("End of the reduced price, that day included"),
            end_sale: bool = Field(False, description="Take the reduced price and its dates away."),
            sku: str | None = Field(None, description="Stock code. It has to be unique."),
            barcode: str | None = Field(None, description="GTIN, UPC, EAN or ISBN. Needs a recent WooCommerce."),
            description: str | None = Field(None, description="Description, in HTML."),
            image: WooCommerceImage | None = Field(None, description="Image."),
            weight: float | None = _measure("Weight"),
            enabled: bool | None = Field(None, description="Let customers buy it, or not."),
            custom_fields: MetaData | None = _custom_fields(),
        ) -> Any:
            body = _some(
                _changes(
                    **_prices(regular_price, sale_price, sale_from, sale_until, end_sale),
                    sku=sku,
                    global_unique_id=barcode,
                    description=description,
                    image=_image(image) if image is not None else None,
                    weight=_number(weight) if weight is not None else None,
                    status={True: "publish", False: "private", None: None}[enabled],
                    meta_data=_meta_changes(custom_fields),
                )
            )
            async with await _open(self) as shop:
                saved = await shop.write(
                    "PUT",
                    f"wc/v3/products/{product_id}/variations/{variation_id}",
                    f"updating variation {variation_id} of product {product_id}",
                    body,
                )
            return _written({"product_id": product_id, **_variation(saved)}, body, saved)

        super().__init__(handler=_update_variation, **kwargs)


class WooCommerceUpdateStock(_WooCommerceTool):
    name: str = "woocommerce_update_stock"
    description: str | None = (
        "Change the stock of a WooCommerce product or of one of its variations. Give one of: quantity, the new total; "
        "change, units to add or take away; or stock_status, for products whose units are not counted."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_stock(
            product_id: int = _identifier("product"),
            variation_id: int | None = Field(
                None, ge=1, description="Variation to change. Required if each variation has its own stock."
            ),
            quantity: int | None = Field(None, ge=0, description="Units available from now on."),
            change: int | None = Field(None, description="Units to add, or to take away if negative."),
            stock_status: StockStatus | None = Field(None, description="Availability, without counting units."),
        ) -> Any:
            if sum(value is not None for value in (quantity, change, stock_status)) != 1 or change == 0:
                raise ValueError("Give one of quantity, change (not 0) or stock_status.")
            fields = ("manage_stock", "stock_quantity", "stock_status", "backorders")
            async with await _open(self) as shop:
                product = await _find_product(shop, product_id, *fields, "variations")
                kind = product.get("type")
                if kind == "variation":
                    raise ValueError(
                        f"{product_id} is a variation. Give it as variation_id, with product_id "
                        f"{product.get('parent_id')}."
                    )
                if kind in ("grouped", "external"):
                    raise ValueError(f"WooCommerce keeps no stock of {kind} products.")
                route, what, current = f"wc/v3/products/{product_id}", f"product {product_id}", product
                if variation_id is not None:
                    route, what = f"{route}/variations/{variation_id}", f"variation {variation_id} of {what}"
                    current = await shop.record(route, what, _fields=("id", *fields))
                    if current.get("manage_stock") == "parent":
                        raise ValueError(
                            f"Variation {variation_id} shares the stock of product {product_id}. Leave variation_id "
                            "out to change it for all of them."
                        )
                elif kind == "variable" and current.get("manage_stock") is not True:
                    shown = ", ".join(map(str, (product.get("variations") or [])[:50]))
                    raise ValueError(f"Each variation has its own stock. Give variation_id, one of: {shown}.")

                counted = current.get("manage_stock") is True
                before = current.get("stock_quantity")
                if stock_status is not None:
                    if counted:
                        raise ValueError(
                            f"The shop counts the units of {what} ({before}), and its status follows from them. "
                            "Give quantity or change."
                        )
                    body: dict[str, Any] = {"stock_status": stock_status}
                elif change is not None:
                    if not counted or before is None:
                        raise ValueError(f"The shop does not count the units of {what}. Give quantity to start.")
                    if before + change < 0 and current.get("backorders") == "no":
                        raise ValueError(f"There are only {before} units of {what}.")
                    # WooCommerce adds it to what there is by then, so a sale in between is not lost.
                    body = {"inventory_delta": change}
                else:
                    body = {"manage_stock": True, "stock_quantity": quantity}
                saved = await shop.write("PUT", route, f"changing the stock of {what}", body)
            if stock_status is None and saved.get("manage_stock") is not True:
                raise WooCommerceError(
                    f"The shop did not keep the stock of {what}: stock management is turned off in WooCommerce > "
                    "Settings > Products > Inventory. With it off, use stock_status."
                )
            return {
                "product_id": product_id,
                **({"variation_id": variation_id} if variation_id is not None else {}),
                "previous": _only(current, ("stock_quantity", "stock_status")),
                **_only(saved, ("stock_quantity", "stock_status")),
                **({"not_saved": ["stock_status"]} if stock_status not in (None, saved.get("stock_status")) else {}),
            }

        super().__init__(handler=_update_stock, **kwargs)


class WooCommerceCreateTerm(_WooCommerceTool):
    name: str = "woocommerce_create_term"
    description: str | None = (
        "Create a category, tag, brand, shipping class, global attribute, or a value of one, in the WooCommerce shop."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_term(
            kind: TermKind = _term_kind(),
            name: str = Field(..., min_length=1, description="Name."),
            attribute_id: int | None = _attribute_id(),
            parent_id: int | None = Field(None, ge=1, description="Category or brand it goes under."),
            description: str | None = Field(None, description="Description. Not for attributes."),
            slug: str | None = Field(None, description="Its part of the address. Made from the name if missing."),
        ) -> Any:
            return await _save_term(self, kind, attribute_id, None, name, parent_id, description, slug)

        super().__init__(handler=_create_term, **kwargs)


async def _save_term(
    tool: Any,
    kind: TermKind,
    attribute_id: int | None,
    term_id: int | None,
    name: str | None,
    parent_id: int | None,
    description: str | None,
    slug: str | None,
) -> dict[str, Any]:
    route = _term_route(kind, attribute_id)
    if parent_id is not None and kind not in ("category", "brand"):
        raise ValueError("Only categories and brands go under another one.")
    if description is not None and kind == "attribute":
        raise ValueError("WooCommerce attributes have no description.")
    if parent_id is not None and parent_id == term_id:
        raise ValueError(f"A {kind} cannot go under itself.")
    body = _some(_changes(name=name, parent=parent_id, description=description, slug=slug))
    thing = kind.replace("_", " ")
    what = f"updating {thing} {term_id}" if term_id else f"creating {thing} {name!r}"
    async with await _open(tool) as shop:
        saved = await shop.write("PUT" if term_id else "POST", f"{route}/{term_id}" if term_id else route, what, body)
    return _only(saved, _TERM_FIELDS)


class WooCommerceUpdateTerm(_WooCommerceTool):
    name: str = "woocommerce_update_term"
    description: str | None = (
        "Rename or move a category, tag, brand, shipping class, global attribute, or a value of one, in the "
        "WooCommerce shop. It changes in every product that has it. Fields left out keep their value."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_term(
            kind: TermKind = _term_kind(),
            term_id: int = _identifier("category, tag, brand, shipping class, attribute or value"),
            attribute_id: int | None = _attribute_id(),
            name: str | None = Field(None, min_length=1, description="Name."),
            parent_id: int | None = Field(
                None, ge=0, description="Category or brand it goes under. 0 takes it to the top."
            ),
            description: str | None = Field(None, description="Description. Not for attributes."),
            slug: str | None = Field(None, description="Its part of the address. Links to the old one break."),
        ) -> Any:
            return await _save_term(self, kind, attribute_id, term_id, name, parent_id, description, slug)

        super().__init__(handler=_update_term, **kwargs)


class WooCommerceCreateOrder(_WooCommerceTool):
    name: str = "woocommerce_create_order"
    description: str | None = (
        "Create an order in the WooCommerce shop, by default pending payment, which emails nobody. With any other "
        "status, or mark_as_paid, WooCommerce emails the customer and the shop and takes the products out of stock, "
        "even if there are not enough. It charges nobody: for the customer to pay, get the order's payment_link."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_order(
            items: list[WooCommerceOrderItem] = Field(..., min_length=1, description="Products."),
            customer_id: int | None = Field(None, ge=1, description="Customer account. Without it, a guest's order."),
            billing: WooCommerceBillingAddress | None = Field(
                None, description="Billing address. The account's is not filled in."
            ),
            shipping: WooCommerceAddress | None = Field(None, description="Address to send it to."),
            shipping_lines: list[WooCommerceShippingLine] | None = Field(None, description="Shipping costs."),
            fees: list[WooCommerceFee] | None = Field(None, description="Other charges."),
            coupon_codes: list[str] | None = Field(None, description="Coupons to apply."),
            status: Literal["pending", "on-hold", "processing", "completed"] = Field(
                "pending", description="'on-hold' waits for a bank transfer; 'processing' is paid and to be sent."
            ),
            mark_as_paid: bool = Field(False, description="Record it as already paid by other means."),
            payment_method: str | None = Field(None, description="Id of a payment method of the shop, e.g. 'bacs'."),
            payment_method_title: str | None = Field(None, description="Name of the payment method for the customer."),
            customer_note: str | None = Field(None, description="Note of the customer. They see it."),
            custom_fields: MetaData | None = _custom_fields(),
        ) -> Any:
            body = _changes(
                status=status,
                set_paid=mark_as_paid or None,
                customer_id=customer_id,
                billing=_address_parts(billing),
                shipping=_address_parts(shipping),
                line_items=_order_items(items),
                shipping_lines=[
                    {"method_id": line.method_id, "method_title": line.title, "total": _number(line.total)}
                    for line in shipping_lines or []
                ]
                or None,
                fee_lines=[{"name": fee.name, "total": _number(fee.total)} for fee in fees or []] or None,
                coupon_lines=[{"code": code} for code in coupon_codes or []] or None,
                payment_method=payment_method,
                payment_method_title=payment_method_title,
                customer_note=customer_note,
                meta_data=_meta_changes(custom_fields),
            )
            async with await _open(self) as shop:
                await _check_items(shop, items)
                await _check_coupons(shop, coupon_codes or [])
                try:
                    saved = await shop.write("POST", "wc/v3/orders", "creating an order", body)
                except WooCommerceError as exc:
                    if exc.code != "woocommerce_rest_invalid_coupon":
                        raise
                    raise WooCommerceError(
                        f"{exc} WooCommerce may have left an order without the coupon: look for it before trying again.",
                        status=exc.status,
                        code=exc.code,
                    ) from None
            return _order(saved)

        super().__init__(handler=_create_order, **kwargs)


class WooCommerceUpdateOrder(_WooCommerceTool):
    name: str = "woocommerce_update_order"
    description: str | None = (
        "Change the addresses, note, payment method, products or coupons of a WooCommerce order. Its products and "
        "coupons can only change while it is pending or on hold. Changing products or an address works out taxes and "
        "totals again. For the status use woocommerce_update_order_status."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_order(
            order_id: int = _identifier("order"),
            billing: WooCommerceBillingAddress | None = Field(None, description="Parts of the billing address."),
            shipping: WooCommerceAddress | None = Field(None, description="Parts of the shipping address."),
            customer_id: int | None = Field(None, ge=0, description="Customer account. 0 makes it a guest's order."),
            customer_note: str | None = Field(None, description="Note of the customer. They see it."),
            payment_method: str | None = Field(None, description="Id of a payment method of the shop, e.g. 'bacs'."),
            payment_method_title: str | None = Field(None, description="Name of the payment method for the customer."),
            add_items: list[WooCommerceOrderItem] | None = Field(None, description="Products to add."),
            change_items: list[WooCommerceQuantityChange] | None = Field(
                None, description="New quantities of products it has. They keep their unit price."
            ),
            coupon_codes: list[str] | None = Field(
                None, description="All its coupons. Replaces the current ones. In a call without products."
            ),
            custom_fields: MetaData | None = _custom_fields(),
        ) -> Any:
            if coupon_codes is not None and (add_items or change_items):
                # Products are saved before a coupon is refused.
                raise ValueError("Change products and coupons in separate calls.")
            body = _changes(
                billing=_address_parts(billing),
                shipping=_address_parts(shipping),
                customer_id=customer_id,
                customer_note=customer_note,
                payment_method=payment_method,
                payment_method_title=payment_method_title,
                line_items=_order_items(add_items or []) or None,
                coupon_lines=[{"code": code} for code in coupon_codes] if coupon_codes is not None else None,
                meta_data=_meta_changes(custom_fields),
            )
            if not change_items:
                _some(body)
            route, what = f"wc/v3/orders/{order_id}", f"order {order_id}"
            async with await _open(self) as shop:
                if add_items or change_items or coupon_codes is not None:
                    order = await shop.record(route, what, _fields=("id", "status", "is_editable", "line_items"))
                    if not _editable(order):
                        raise ValueError(
                            f"Order {order_id} is {order.get('status')!r}: WooCommerce only lets the products and "
                            "coupons of pending or on-hold orders change. Refund it, or create another order."
                        )
                    await _check_items(shop, add_items) if add_items else None
                    await _check_coupons(shop, coupon_codes or [])
                    if change_items:
                        body["line_items"] = [*_new_quantities(order, change_items), *body.get("line_items", [])]
                return _order(await shop.write("PUT", route, f"updating {what}", body))

        super().__init__(handler=_update_order, **kwargs)


class WooCommerceUpdateOrderStatus(_WooCommerceTool):
    name: str = "woocommerce_update_order_status"
    description: str | None = (
        "Move a WooCommerce order to another status. WooCommerce emails the customer when it becomes processing, "
        "on-hold or completed, and in recent versions also failed or cancelled; it cannot be asked not to. Processing, "
        "on-hold and completed take the products out of stock, and cancelled or pending put them back. It does "
        "nothing if the order already has that status. To refund, use woocommerce_refund_order."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_order_status(
            order_id: int = _identifier("order"),
            status: str = Field(
                ...,
                pattern=_SLUG,
                description="pending, processing, on-hold, completed, cancelled, failed, or one a plugin adds.",
            ),
        ) -> Any:
            status = status.removeprefix("wc-")
            if status == "refunded":
                raise ValueError(
                    "The status 'refunded' marks the whole order as refunded without returning any money. "
                    "Use woocommerce_refund_order."
                )
            route, what = f"wc/v3/orders/{order_id}", f"order {order_id}"
            async with await _open(self) as shop:
                previous = (await shop.record(route, what, _fields=("id", "status"))).get("status")
                if previous == status:
                    return {"id": order_id, "previous_status": previous, "status": status, "changed": False}
                saved = await shop.write("PUT", route, f"moving {what} to {status!r}", {"status": status})
            return {
                "id": order_id,
                "previous_status": previous,
                "status": saved.get("status"),
                "changed": saved.get("status") != previous,
            }

        super().__init__(handler=_update_order_status, **kwargs)


class WooCommerceAddOrderNote(_WooCommerceTool):
    name: str = "woocommerce_add_order_note"
    description: str | None = (
        "Add a note to a WooCommerce order. By default only the shop sees it. With send_to_customer the customer gets "
        "it by email."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _add_order_note(
            order_id: int = _identifier("order"),
            note: str = Field(..., min_length=1, description="Text of the note."),
            send_to_customer: bool = Field(False, description="Email it to the customer, who also sees it later."),
        ) -> Any:
            body = {"note": note, "customer_note": send_to_customer}
            async with await _open(self) as shop:
                what = f"adding a note to order {order_id}"
                saved = await shop.write("POST", f"wc/v3/orders/{order_id}/notes", what, body)
            return {"order_id": order_id, **_only(saved, _NOTE_FIELDS)}

        super().__init__(handler=_add_order_note, **kwargs)


class WooCommerceRefundOrder(_WooCommerceTool):
    name: str = "woocommerce_refund_order"
    description: str | None = (
        "Refund all or part of a WooCommerce order. By default it only records the refund, and the money has to be "
        "returned by other means. With return_money the payment provider sends the money back to the customer, which "
        "cannot be undone. Either way the customer gets an email, and an order refunded in full becomes 'refunded'."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _refund_order(
            order_id: int = _identifier("order"),
            amount: float = Field(
                ..., gt=0, allow_inf_nan=False, description="Money to refund, tax included, in the order's currency."
            ),
            reason: str | None = Field(None, description="Reason. The customer sees it."),
            items: list[WooCommerceRefundItem] | None = Field(
                None,
                description="Lines the amount belongs to, so that reports and stock are right. With their taxes they "
                "have to add up to the amount. Without them it is refunded as a sum.",
            ),
            return_money: bool = Field(
                False, description="Send the money back through the payment provider. Real money: it cannot be undone."
            ),
            restock_items: bool = Field(False, description="Put the units in items back in stock."),
        ) -> Any:
            if restock_items and not any(item.quantity for item in items or []):
                raise ValueError("restock_items needs the products in items, with their quantity.")
            route, what = f"wc/v3/orders/{order_id}", f"order {order_id}"
            money = Decimal(_number(amount))
            fields = ("id", "status", "currency", "total", "refunds", *_ORDER_LINES)
            async with await _open(self) as shop:
                order = await shop.record(route, what, _fields=fields)
                earlier = order.get("refunds") or []
                left = Decimal(str(order["total"])) + sum(
                    (Decimal(str(refund.get("total") or 0)) for refund in earlier), Decimal(0)
                )
                if money > left:
                    raise ValueError(f"Only {left} {order.get('currency')} of order {order_id} is left to refund.")
                lines: list[dict[str, Any]] = []
                if items:
                    refunds = (
                        (await shop.records(f"{route}/refunds", f"the refunds of {what}", per_page=_MAX_PAGE))[0]
                        if earlier
                        else []
                    )
                    lines, total = _refund_lines(order, items, _refunded_lines(refunds))
                    # Each line can be a cent away from what the shop rounded together.
                    if abs(total - money) > Decimal("0.01") * len(items):
                        raise ValueError(
                            f"The items add up to {total} {order.get('currency')} with their taxes, not to {money}. "
                            "Correct the amount or the items. Nothing was refunded."
                        )
                # WooCommerce does both unless told not to.
                body = _changes(amount=format(money, "f"), reason=reason, line_items=lines or None) | {
                    "api_refund": return_money,
                    "api_restock": restock_items,
                }
                saved = await shop.write("POST", f"{route}/refunds", f"refunding {money} of {what}", body)
            return {
                "order_id": order_id,
                **_refund(saved),
                "money_returned": bool(saved.get("refunded_payment")),
                "left_to_refund": format(left - money, "f"),
            }

        super().__init__(handler=_refund_order, **kwargs)


class WooCommerceCreateCustomer(_WooCommerceTool):
    name: str = "woocommerce_create_customer"
    description: str | None = (
        "Create a customer account in the WooCommerce shop. WooCommerce emails the person about their new account. "
        "They set their own password: nobody else sees one."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_customer(
            email: str = Field(..., min_length=3, description="Email, which is also the login. It has to be new."),
            first_name: str | None = Field(None, description="First name."),
            last_name: str | None = Field(None, description="Last name."),
            billing: WooCommerceBillingAddress | None = Field(None, description="Billing address."),
            shipping: WooCommerceAddress | None = Field(None, description="Shipping address."),
            custom_fields: MetaData | None = _custom_fields(),
        ) -> Any:
            body = _changes(
                email=email,
                first_name=first_name,
                last_name=last_name,
                billing=_address_parts(billing),
                shipping=_address_parts(shipping),
                meta_data=_meta_changes(custom_fields),
            )
            async with await _open(self) as shop:
                what = f"creating a customer with email {email}"
                try:
                    saved = await shop.write("POST", "wc/v3/customers", what, body)
                except WooCommerceError as exc:
                    # Some shops do not make the password themselves, and refuse the request before doing anything.
                    if exc.code != "rest_missing_callback_param":
                        raise
                    saved = await shop.write(
                        "POST", "wc/v3/customers", what, {**body, "password": secrets.token_urlsafe(24)}
                    )
            return _only(saved, _CUSTOMER_FIELDS)

        super().__init__(handler=_create_customer, **kwargs)


class WooCommerceUpdateCustomer(_WooCommerceTool):
    name: str = "woocommerce_update_customer"
    description: str | None = (
        "Change the name, email or addresses of a WooCommerce customer. Fields and parts of an address left out keep "
        "their value. A new email changes their login, and WordPress tells the old one. It does not change the "
        "accounts of the people who run the shop, nor orders already placed."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_customer(
            customer_id: int = _identifier("customer"),
            email: str | None = Field(None, min_length=3, description="Email, which is also the login."),
            first_name: str | None = Field(None, description="First name."),
            last_name: str | None = Field(None, description="Last name."),
            billing: WooCommerceBillingAddress | None = Field(None, description="Parts of the billing address."),
            shipping: WooCommerceAddress | None = Field(None, description="Parts of the shipping address."),
            custom_fields: MetaData | None = _custom_fields(),
        ) -> Any:
            body = _some(
                _changes(
                    email=email,
                    first_name=first_name,
                    last_name=last_name,
                    billing=_address_parts(billing),
                    shipping=_address_parts(shipping),
                    meta_data=_meta_changes(custom_fields),
                )
            )
            async with await _open(self) as shop:
                await _check_buyer(shop, customer_id)
                saved = await shop.write(
                    "PUT", f"wc/v3/customers/{customer_id}", f"updating customer {customer_id}", body
                )
            return _only(saved, _CUSTOMER_FIELDS)

        super().__init__(handler=_update_customer, **kwargs)


def _coupon(
    *,
    discount_type: str | None,
    amount: float | None,
    date_expires: str | None,
    minimum_amount: float | None,
    maximum_amount: float | None,
    **values: Any,
) -> dict[str, Any]:
    if discount_type == "percent" and amount is not None and amount > 100:
        raise ValueError("A percentage cannot be over 100.")
    if minimum_amount and maximum_amount and minimum_amount > maximum_amount:
        raise ValueError("minimum_amount is higher than maximum_amount.")
    return _changes(
        discount_type=discount_type,
        amount=_number(amount) if amount is not None else None,
        date_expires=_moment(date_expires).isoformat() if date_expires else date_expires,
        minimum_amount=_number(minimum_amount) if minimum_amount is not None else None,
        maximum_amount=_number(maximum_amount) if maximum_amount is not None else None,
        **values,
    )


DiscountType = Literal["percent", "fixed_cart", "fixed_product"]


class WooCommerceCreateCoupon(_WooCommerceTool):
    name: str = "woocommerce_create_coupon"
    description: str | None = "Create a discount coupon in the WooCommerce shop. Customers can use it right away."

    def __init__(self, **kwargs: Any) -> None:
        async def _create_coupon(
            code: str = Field(..., min_length=1, description="Code customers type. Upper and lower case are the same."),
            discount_type: DiscountType = Field(
                ..., description="Percentage, fixed amount off the cart, or fixed amount off each product."
            ),
            amount: float = Field(
                ..., gt=0, allow_inf_nan=False, description="Discount: 10 is 10% or 10 of the currency."
            ),
            date_expires: str | None = _day("Moment it stops working: a day alone means as it begins"),
            description: str | None = Field(None, description="Note for the shop."),
            usage_limit: int | None = Field(None, ge=1, description="Times it can be used in total."),
            usage_limit_per_user: int | None = Field(None, ge=1, description="Times each customer can use it."),
            individual_use: bool | None = Field(None, description="Do not combine it with other coupons."),
            free_shipping: bool | None = Field(
                None, description="Also gives free shipping, if the shop has a method that asks for a coupon."
            ),
            minimum_amount: float | None = _price("Lowest cart it works with."),
            maximum_amount: float | None = _price("Highest cart it works with."),
            product_ids: list[int] | None = Field(None, description="Only for these products."),
            excluded_product_ids: list[int] | None = Field(None, description="Not for these products."),
            category_ids: list[int] | None = Field(None, description="Only for these categories."),
            exclude_sale_items: bool | None = Field(None, description="Not for products already reduced."),
            allowed_emails: list[str] | None = Field(
                None, description="Only for these billing emails, e.g. ['ana@example.com', '*@example.com']."
            ),
        ) -> Any:
            body = _coupon(
                code=code,
                discount_type=discount_type,
                amount=amount,
                date_expires=date_expires or None,
                description=description,
                usage_limit=usage_limit,
                usage_limit_per_user=usage_limit_per_user,
                individual_use=individual_use,
                free_shipping=free_shipping,
                minimum_amount=minimum_amount,
                maximum_amount=maximum_amount,
                product_ids=product_ids,
                excluded_product_ids=excluded_product_ids,
                product_categories=category_ids,
                exclude_sale_items=exclude_sale_items,
                email_restrictions=allowed_emails,
            )
            async with await _open(self) as shop:
                saved = await shop.write("POST", "wc/v3/coupons", f"creating coupon {code!r}", body)
            return _only(saved, _COUPON_FIELDS)

        super().__init__(handler=_create_coupon, **kwargs)


class WooCommerceUpdateCoupon(_WooCommerceTool):
    name: str = "woocommerce_update_coupon"
    description: str | None = (
        "Change a discount coupon of the WooCommerce shop. Fields left out keep their value; a list replaces the "
        "whole one. To stop a coupon from working, use woocommerce_move_to_trash."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_coupon(
            coupon_id: int = _identifier("coupon"),
            code: str | None = Field(None, min_length=1, description="Code customers type."),
            discount_type: DiscountType | None = Field(
                None, description="Percentage, fixed amount off the cart, or fixed amount off each product."
            ),
            amount: float | None = Field(
                None, gt=0, allow_inf_nan=False, description="Discount: 10 is 10% or 10 of the currency."
            ),
            date_expires: str | None = Field(
                None,
                description="Moment it stops working, as YYYY-MM-DD (as that day begins) or YYYY-MM-DDTHH:MM:SS in "
                "the shop's time zone. '' to never expire.",
            ),
            description: str | None = Field(None, description="Note for the shop."),
            usage_limit: int | None = Field(None, ge=0, description="Times it can be used in total. 0 for no limit."),
            usage_limit_per_user: int | None = Field(None, ge=0, description="The same for each customer."),
            individual_use: bool | None = Field(None, description="Do not combine it with other coupons."),
            free_shipping: bool | None = Field(None, description="Also gives free shipping."),
            minimum_amount: float | None = _price("Lowest cart it works with. 0 for any."),
            maximum_amount: float | None = _price("Highest cart it works with. 0 for any."),
            product_ids: list[int] | None = Field(None, description="Only for these products. [] for all."),
            excluded_product_ids: list[int] | None = Field(None, description="Not for these products."),
            category_ids: list[int] | None = Field(None, description="Only for these categories. [] for all."),
            exclude_sale_items: bool | None = Field(None, description="Not for products already reduced."),
            allowed_emails: list[str] | None = Field(None, description="Only for these billing emails. [] for all."),
        ) -> Any:
            body = _some(
                _coupon(
                    code=code,
                    discount_type=discount_type,
                    amount=amount,
                    date_expires=date_expires,
                    description=description,
                    usage_limit=usage_limit,
                    usage_limit_per_user=usage_limit_per_user,
                    individual_use=individual_use,
                    free_shipping=free_shipping,
                    minimum_amount=minimum_amount,
                    maximum_amount=maximum_amount,
                    product_ids=product_ids,
                    excluded_product_ids=excluded_product_ids,
                    product_categories=category_ids,
                    exclude_sale_items=exclude_sale_items,
                    email_restrictions=allowed_emails,
                )
            )
            async with await _open(self) as shop:
                saved = await shop.write("PUT", f"wc/v3/coupons/{coupon_id}", f"updating coupon {coupon_id}", body)
            return _only(saved, _COUPON_FIELDS)

        super().__init__(handler=_update_coupon, **kwargs)


class WooCommerceModerateReview(_WooCommerceTool):
    name: str = "woocommerce_moderate_review"
    description: str | None = (
        "Approve a review of a product of the WooCommerce shop, hold it, or send it to spam or to the trash. Only "
        "approved reviews are public and count for the rating."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _moderate_review(
            review_id: int = _identifier("review"),
            status: Literal["approved", "hold", "spam", "trash"] = Field(..., description="Where it goes."),
        ) -> Any:
            route, what = f"wc/v3/products/reviews/{review_id}", f"review {review_id}"
            async with await _open(self) as shop:
                try:
                    previous = (await shop.record(route, what, _fields=("id", "status"))).get("status")
                except WooCommerceError as exc:
                    if exc.status != 403:
                        raise
                    raise WooCommerceError(
                        f"{exc} Older versions of WooCommerce say the same when the review does not exist.",
                        status=exc.status,
                        code=exc.code,
                    ) from None
                saved = await shop.write("PUT", route, f"moving {what} to {status!r}", {"status": status})
            return {**_only(saved, _REVIEW_FIELDS), "previous_status": previous}

        super().__init__(handler=_moderate_review, **kwargs)


class WooCommerceMoveToTrash(_WooCommerceTool):
    name: str = "woocommerce_move_to_trash"
    description: str | None = (
        "Move a product, order or coupon of the WooCommerce shop to the trash. WordPress empties it after 30 days "
        "unless the shop changed that; until then it can be restored in WordPress. A product takes its variations "
        "along. An order does not put its products back in stock: cancel it first for that."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _move_to_trash(
            kind: Literal["product", "order", "coupon"] = Field(..., description="What it is."),
            id: int = _identifier("product, order or coupon"),
        ) -> Any:
            route = f"wc/v3/{kind}s/{id}"
            async with await _open(self) as shop:
                try:
                    saved = await shop.write("DELETE", route, f"moving {kind} {id} to the trash")
                except WooCommerceError as exc:
                    if exc.status != 500 or exc.code != "woocommerce_rest_cannot_delete":
                        raise
                    # WooCommerce 7.9 answers this for a coupon it did move.
                    saved = await shop.record(route, f"{kind} {id}")
                    if saved.get("status") != "trash":
                        raise
            label = saved.get("name") or saved.get("number") or saved.get("code")
            return {"kind": kind, "id": id, "name": label, "in_trash": True}

        super().__init__(handler=_move_to_trash, **kwargs)
