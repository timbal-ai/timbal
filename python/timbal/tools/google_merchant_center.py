"""Google Merchant Center tools over the Merchant API (``https://merchantapi.googleapis.com``), version 1.

They used the Content API for Shopping until Google retired it on 18 August 2026
(https://developers.google.com/shopping-content/guides/sunset). What changed for whoever calls these tools:

- A product id is ``contentLanguage~feedLabel~offerId`` (``en~US~sku123``), with ``local~`` before it for products
  only sold in stores. The old ``online:en:US:sku123`` says the same, so it is still accepted and translated.
- A product is written to a data source, and Google takes the attributes under ``productAttributes``, with prices in
  micros. A product written the old way is refused with what to change.
- Reading gives the processed product, with its status in it. There is no separate service for statuses.

Login, first match wins: tool field ``token``, ``Integration("google_merchant_center")`` (credential ``token``), env
``GOOGLE_MERCHANT_CENTER_ACCESS_TOKEN``, read only without an integration. It is a Google OAuth access token with the
scope ``https://www.googleapis.com/auth/content``, the one the Content API used.

Google also wants the Cloud project that issued the login registered, once, in a Merchant Center account of its owner:
https://developers.google.com/merchant/api/guides/quickstart/registration. No tool does it: a project can be
registered in one account only, so doing it with a customer's login would tie the project to that customer.

Reading tools declare ``read_only``. The others change the account.
"""

import asyncio
import base64
import binascii
import os
import re
from collections.abc import Iterator
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field, SecretStr

from ..core.tool import Tool
from ..platform.integrations import Integration

if TYPE_CHECKING:
    import httpx

_API = "https://merchantapi.googleapis.com"
_REGISTRATION = "https://developers.google.com/merchant/api/guides/quickstart/registration"

_MAX_MESSAGE = 1_000
_MAX_RETRIES = 2
#: Longest wait before trying again. Past it the error says how long Google asked for.
_MAX_WAIT = 10.0

_ACCOUNT = re.compile(r"(?:accounts/)?([0-9]+)")
_DATA_SOURCE = re.compile(r"(?:accounts/([0-9]+)/dataSources/)?([0-9]+)")
_PRODUCT_NAME = re.compile(r"accounts/([0-9]+)/(?:products|productInputs)/(.+)", re.DOTALL)
_PRODUCT_ID = re.compile(r"(?:local~)?[A-Za-z]{2,3}(?:-[A-Za-z0-9]+)*~[^~/\s]+~.+", re.DOTALL)
#: What the Content API called a product: channel:contentLanguage:feedLabel (or targetCountry):offerId.
_CONTENT_API_ID = re.compile(r"(online|local):([^:]+):([^:]+):(.+)", re.DOTALL)
_ATTRIBUTE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
#: A comma or a dot in a name would be read as another field of the update mask.
_CUSTOM_ATTRIBUTE = re.compile(r"[\w -]+")

_IDENTITY_FIELDS = ("offerId", "contentLanguage", "feedLabel")
_INPUT_FIELDS = frozenset({*_IDENTITY_FIELDS, "legacyLocal", "versionNumber", "productAttributes", "customAttributes"})
_UPDATE_FIELDS = frozenset({"productAttributes", "customAttributes"})
#: Fields Google fills in. They come with a product that was read.
_OUTPUT_FIELDS = frozenset(
    {
        "name",
        "product",
        "base64EncodedName",
        "base64EncodedProduct",
        "dataSource",
        "productStatus",
        "automatedDiscounts",
        "archived",
    }
)
_CONTENT_API_FIELDS = {
    "targetCountry": "targetCountry no longer exists: its value goes in feedLabel",
    "channel": "channel no longer exists: leave it out, or set legacyLocal to true for a product only sold in stores",
    "id": "id is now made of contentLanguage, feedLabel and offerId",
    "kind": "kind no longer exists",
    "source": "source no longer exists",
}
_CONTENT_API_ATTRIBUTES = {
    "gtin": "gtin is now gtins, a list",
    "sizes": "sizes is now size, a single text",
    "sizeType": "sizeType is now sizeTypes, a list",
    "additionalSizeType": "additionalSizeType is now part of sizeTypes, a list",
}

Metric = Literal["clicks", "impressions", "click_through_rate", "conversions", "conversion_value", "conversion_rate"]
Segment = Literal[
    "date",
    "week",
    "offer_id",
    "title",
    "brand",
    "marketing_method",
    "customer_country_code",
    "store_type",
    "category_l1",
    "category_l2",
    "category_l3",
    "category_l4",
    "category_l5",
    "product_type_l1",
    "product_type_l2",
    "product_type_l3",
    "product_type_l4",
    "product_type_l5",
    "custom_label0",
    "custom_label1",
    "custom_label2",
    "custom_label3",
    "custom_label4",
]


class GoogleMerchantError(ValueError):
    """Google refused a request, or could not be reached."""

    def __init__(self, message: str, *, status: int | None = None, reason: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.reason = reason


# ---------------------------------------------------------------------------
# Login and names
# ---------------------------------------------------------------------------


async def _resolve_token(tool: Any) -> str:
    if tool.token is not None:
        token = tool.token.get_secret_value()
    elif isinstance(tool.integration, Integration):
        token = (await tool.integration.resolve()).get("token")
    else:
        token = os.getenv("GOOGLE_MERCHANT_CENTER_ACCESS_TOKEN")
    token = str(token or "").strip()
    if not token:
        raise ValueError(
            "Google Merchant Center credentials not found. Configure an integration, pass token or set "
            "GOOGLE_MERCHANT_CENTER_ACCESS_TOKEN."
        )
    if not re.fullmatch(r"[\x21-\x7e]+", token):  # httpx would repeat it in its own error
        raise ValueError("The Google Merchant Center token has characters no access token has. Check how it was set.")
    return token


def _account_id(value: str) -> str:
    match = _ACCOUNT.fullmatch(str(value).strip())
    if not match:
        raise ValueError(f"{value!r} is not a Merchant Center account ID. It is a number, such as 123456789.")
    return match.group(1)


def _resolve_merchant_id(tool: Any, merchant_id: str | None, named: str | None = None) -> str:
    """The account to work on. `named` is the one a full resource name carries, which `merchant_id` cannot change."""
    if named:
        if merchant_id and _account_id(merchant_id) != named:
            raise ValueError(f"The name given belongs to account {named}, not to account {merchant_id}.")
        return named
    resolved = merchant_id or tool.default_merchant_id or os.getenv("GOOGLE_MERCHANT_ID")
    if not resolved:
        raise ValueError(
            "Merchant ID is required. Pass merchant_id, set default_merchant_id on the tool, or set GOOGLE_MERCHANT_ID."
        )
    return _account_id(resolved)


def _decoded(text: str) -> str | None:
    """What an unpadded base64url text holds."""
    try:
        return base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True).decode()
    except (binascii.Error, ValueError):
        return None


def _product_id(given: str) -> tuple[str | None, str]:
    """The account a product's name carries, if any, and its id as ``contentLanguage~feedLabel~offerId``.

    Takes the id, the full name, either of them in base64url as Google returns them, and the Content API's id. Google
    documents the ids in reports with the channel before them, ``online~en~US~sku123``: that is read too.
    """
    account, text = None, given.strip()
    if name := _PRODUCT_NAME.fullmatch(text):
        account, text = name.groups()
    if old := _CONTENT_API_ID.fullmatch(text):
        channel, language, label, offer = old.groups()
        text = f"{'local~' if channel == 'local' else ''}{language}~{label}~{offer}"
    elif "~" not in text:
        text = _decoded(text) or text
    text = text.removeprefix("online~")
    if not _PRODUCT_ID.fullmatch(text):
        raise ValueError(
            f"{given!r} is not a product ID. It is contentLanguage~feedLabel~offerId, such as en~US~sku123, or "
            "local~en~US~sku123 for a product only sold in stores. google_merchant_list_products returns it in 'name'."
        )
    return account, text


def _encoded(product: str) -> str:
    """Google recommends base64url for every product id, and needs it for those with characters such as ``/``."""
    return base64.urlsafe_b64encode(product.encode()).decode().rstrip("=")


def _data_source(account: str, given: str) -> str:
    match = _DATA_SOURCE.fullmatch(str(given).strip())
    if not match:
        raise ValueError(
            f"{given!r} is not a data source. Use its number or its name, accounts/123/dataSources/456. "
            "google_merchant_list_datafeeds returns them."
        )
    return f"accounts/{match.group(1) or account}/dataSources/{match.group(2)}"


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


def _reported(response: "httpx.Response") -> dict[str, Any]:
    """The error object of an answer, or an empty one if it is not Google's JSON."""
    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        return {}
    return error if isinstance(error, dict) else {}


def _reason(error: dict[str, Any]) -> str | None:
    """Google's stable identifier of an error. Not every sub-API sends it yet."""
    for detail in error.get("details") or []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("google.rpc.ErrorInfo"):
            return (detail.get("metadata") or {}).get("REASON") or detail.get("reason")
    return None


def _advice(status: int, error: dict[str, Any], reason: str | None, what: str, *, write: bool) -> str:
    """What went wrong and what to do about it. `what` names what was asked for."""
    said = str(error.get("message", ""))
    if status == 401:
        # The documentation gives this message but no reason for it.
        if "not registered" in said:
            return (
                "The Google Cloud project behind this login is not registered to use the Merchant API. Signing in "
                "again does not help: whoever owns the project registers it once, in their own Merchant Center "
                f"account, and calls work some 5 minutes later. See {_REGISTRATION}."
            )
        if reason == "PERMISSION_DENIED_ACCOUNTS":
            return (
                "The Google user of this login has no access to that Merchant Center account. "
                "google_merchant_list_accounts shows the ones it can use."
            )
        return "Google did not accept the login: the token expired or is wrong. Sign in again or renew the token."
    if status == 403:
        return (
            "This login may not do that. Check that the user has the access right in Merchant Center (reports need "
            "'Performance and insights'), that the token has the scope https://www.googleapis.com/auth/content and "
            "that the Merchant API is enabled in the Google Cloud project."
        )
    if status == 410 or (status == 404 and not error):
        return (
            "Google no longer serves the version of the API these tools use. Trying again does not help: update Timbal."
        )
    if status == 404:
        missing = f"{what[0].upper()}{what[1:]}{' or its data source' if write else ''}"
        return f"{missing} was not found. What was just written takes several minutes to appear."
    if status == 429:
        return "The account reached a request limit of the Merchant API. Wait before asking again."
    if status >= 500:
        return "Google could not answer. Try again later."
    return f"Google refused the request for {what}."


def _refusal(response: "httpx.Response", what: str, *, write: bool) -> GoogleMerchantError:
    status = response.status_code
    error = _reported(response)
    reason = _reason(error)
    message = f"{_advice(status, error, reason, what, write=write)} Google answered HTTP {status}"
    if reason:
        message += f" ({reason})"
    message += f": {error['message']}" if error.get("message") else "."
    if len(message) > _MAX_MESSAGE:
        message = f"{message[:_MAX_MESSAGE]}..."
    # After the cut: a long error must not hide it.
    if write and status >= 500:
        message += f" The change to {what} may have been made: read it before trying again."
    return GoogleMerchantError(message, status=status, reason=reason)


def _wait(response: "httpx.Response", attempt: int) -> float | None:
    """Seconds before asking again, or None when it is not worth it."""
    if response.status_code not in (429, 500, 502, 503, 504) or "daily_limit" in response.text:
        return None
    try:
        wait = float(response.headers["retry-after"])
    except (KeyError, ValueError):
        wait = 2.0**attempt
    return wait if 0 <= wait <= _MAX_WAIT else None


async def _send(
    token: str,
    method: str,
    path: str,
    what: str,
    *,
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
    write: bool = False,
) -> dict[str, Any]:
    """One call. A read is tried again when Google is busy, a write never is."""
    import httpx

    query = {name: value for name, value in (params or {}).items() if value is not None}
    headers = {"Authorization": f"Bearer {token}"}
    attempt = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
        while True:
            try:
                response = await client.request(method, f"{_API}/{path}", params=query, json=body, headers=headers)
            except httpx.RequestError as exc:
                failure = f"Could not reach Google ({type(exc).__name__})."
                if write and not isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
                    failure = (
                        f"The connection to Google failed before it answered ({type(exc).__name__}). "
                        f"The change to {what} may have been made: read it before trying again."
                    )
                raise GoogleMerchantError(failure) from None
            wait = None if write or attempt >= _MAX_RETRIES else _wait(response, attempt)
            if wait is None:
                break
            await asyncio.sleep(wait)
            attempt += 1
    if response.status_code >= 300:
        raise _refusal(response, what, write=write)
    try:
        answer = response.json() if response.content.strip() else {}
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        raise GoogleMerchantError("What answered is not the Merchant API.", status=response.status_code)
    return answer


def _page(answer: dict[str, Any], field: str, items: list[Any]) -> dict[str, Any]:
    """A page of results. Google leaves out an empty list, and the token on the last page."""
    page: dict[str, Any] = {field: items}
    if answer.get("nextPageToken"):
        page["nextPageToken"] = answer["nextPageToken"]
    return page


def _without(record: dict[str, Any], *fields: str) -> dict[str, Any]:
    """`record` without `fields`, nor the names Google repeats in base64: these tools encode them themselves."""
    return {
        name: value
        for name, value in record.items()
        if name not in fields and name not in ("base64EncodedName", "base64EncodedProduct")
    }


def _status(product: dict[str, Any]) -> dict[str, Any]:
    """What a product's status is about, and the status."""
    attributes = product.get("productAttributes") or {}
    summary = {name: product[name] for name in ("name", *_IDENTITY_FIELDS) if name in product}
    summary |= {name: attributes[name] for name in ("title", "link") if name in attributes}
    return {**summary, **(product.get("productStatus") or {})}


def _shown_data_source(source: dict[str, Any]) -> dict[str, Any]:
    """A data source without the login Google uses to fetch its file."""
    settings = (source.get("fileInput") or {}).get("fetchSettings")
    if not settings:
        return source
    shown = {name: value for name, value in settings.items() if name not in ("username", "password")}
    if "fetchUri" in shown:
        shown["fetchUri"] = re.sub(r"(?<=://)[^/?#]*@", "", str(shown["fetchUri"]))
    return {**source, "fileInput": {**source["fileInput"], "fetchSettings": shown}}


# ---------------------------------------------------------------------------
# Writing products
# ---------------------------------------------------------------------------


def _old_prices(value: Any, path: str) -> Iterator[str]:
    """The prices written as the Content API took them, each with how to write it now."""
    if isinstance(value, dict):
        if "currency" in value and "value" in value:
            try:
                micros = str(int(Decimal(str(value["value"])) * 1_000_000))
            except (InvalidOperation, ValueError, OverflowError):
                micros = "<amount x 1000000>"
            yield f"{path} is now {{'amountMicros': '{micros}', 'currencyCode': '{value['currency']}'}}"
        else:
            for name, inner in value.items():
                yield from _old_prices(inner, f"{path}.{name}")
    elif isinstance(value, list):
        for inner in value:
            yield from _old_prices(inner, path)


def _check_product(product: dict[str, Any], allowed: frozenset[str], required: tuple[str, ...] = ()) -> None:
    """Raise everything Google would refuse in `product` at once, with how to write it."""
    known = _INPUT_FIELDS | _OUTPUT_FIELDS | _CONTENT_API_FIELDS.keys()
    # An update cannot change what identifies the product, whatever its name is now.
    renamed = _CONTENT_API_FIELDS if required else {}
    problems = [text for name, text in renamed.items() if name in product]
    if loose := [name for name in product if name not in known]:
        problems.append(f"{', '.join(loose)}: attributes go inside productAttributes")
    if fixed := [name for name in product if name in known and name not in allowed and name not in renamed]:
        problems.append(f"{', '.join(fixed)}: this cannot be written here, leave it out")
    attributes = product.get("productAttributes") or {}
    if not isinstance(attributes, dict):
        problems.append("productAttributes is an object, such as {'title': 'Mug'}")
        attributes = {}
    present = {**product, **attributes}
    problems += [text for name, text in _CONTENT_API_ATTRIBUTES.items() if name in present]
    for name, value in present.items():
        if name != "productAttributes":
            problems += _old_prices(value, name)
    if missing := [name for name in required if not product.get(name)]:
        problems.append(f"{', '.join(missing)}: required")
    if problems:
        raise ValueError(f"Nothing was sent. The product is not as the Merchant API takes it. {'; '.join(problems)}.")


def _changes(product: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """The body of an update and its mask: what is in the mask and not in the body is deleted.

    The mask is always sent. Without it Google skips the attributes with an empty value instead of clearing them.
    """
    attributes = product.get("productAttributes") or {}
    custom = product.get("customAttributes") or []
    if not isinstance(custom, list) or not all(isinstance(item, dict) and item.get("name") for item in custom):
        raise ValueError("customAttributes is a list of {'name': ..., 'value': ...}.")
    names = [str(item["name"]) for item in custom]
    refused = [name for name in attributes if not _ATTRIBUTE.fullmatch(name)]
    refused += [name for name in names if not _CUSTOM_ATTRIBUTE.fullmatch(name)]
    if refused:
        raise ValueError(f"{refused[0]!r} cannot be used as the name of an attribute in an update.")
    if not attributes and not names:
        raise ValueError("There is nothing to update: pass the attributes to change in productAttributes.")
    body: dict[str, Any] = {}
    if kept := {name: value for name, value in attributes.items() if value is not None}:
        body["productAttributes"] = kept
    if kept := [item for item in custom if item.get("value") is not None or item.get("groupValues")]:
        body["customAttributes"] = kept
    # The reference of the method says `custom_attribute.`, which is not a field. Google's guide and samples use the
    # field: https://developers.google.com/merchant/api/guides/products/frequent-updates
    mask = [f"productAttributes.{name}" for name in attributes] + [f"customAttributes.{name}" for name in names]
    return body, ",".join(mask)


async def _own_data_source(token: str, account: str, product: str) -> str:
    """The primary data source a product is in: Google says to look it up before changing one, not to guess it."""
    path = f"products/v1/accounts/{account}/products/{_encoded(product)}"
    source = (await _send(token, "GET", path, f"the product {product}")).get("dataSource")
    if not source:
        raise GoogleMerchantError(f"Google does not say which data source {product} is in. Pass data_source.")
    return source


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _text(value: str) -> str:
    """A text in Google's query language, which has two kinds of quotes and no escape."""
    quote = '"' if "'" in value else "'"
    if quote in value or "\\" in value or not value.isprintable():
        raise ValueError(f"{value!r} has characters that cannot be used in a report filter.")
    return f"{quote}{value}{quote}"


def _day(value: Any) -> Any:
    if isinstance(value, dict) and {"year", "month", "day"} <= value.keys():
        return f"{value['year']:04}-{value['month']:02}-{value['day']:02}"
    return value


async def _report(
    tool: Any, merchant_id: str | None, query: str, max_results: int, page_token: str | None
) -> dict[str, Any]:
    merchant = _resolve_merchant_id(tool, merchant_id)
    body: dict[str, Any] = {"query": query, "pageSize": max_results}
    if page_token:
        body["pageToken"] = page_token
    token = await _resolve_token(tool)
    answer = await _send(token, "POST", f"reports/v1/accounts/{merchant}/reports:search", "the report", body=body)
    # Each row comes under the name of its table, and there is only one table in a query.
    rows = [next(iter(row.values()), {}) for row in answer.get("results", [])]
    return _page(answer, "rows", [{name: _day(value) for name, value in row.items()} for row in rows])


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _merchant_id() -> Any:
    return Field(None, description="Merchant Center account ID")


def _max_results(what: str, most: int, default: int = 250) -> Any:
    """Google lowers a number over `most` instead of refusing it, so it is only said."""
    return Field(default, ge=1, description=f"Maximum {what} to return, up to {most} a page")


def _page_token() -> Any:
    return Field(None, description="Pagination token: nextPageToken of the previous page, with the same arguments")


def _product() -> Any:
    return Field(
        ...,
        description="Product ID as contentLanguage~feedLabel~offerId, e.g. en~US~sku123, or its full name",
    )


class _GoogleMerchantTool(Tool):
    """Login fields shared by every Merchant Center tool."""

    integration: Annotated[str, Integration("google_merchant_center")] | None = None
    token: SecretStr | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {**super().get_config(), **self._annotate_config({"integration": self.integration, "token": self.token})}


class _GoogleMerchantAccountTool(_GoogleMerchantTool):
    """A tool that works on one account."""

    default_merchant_id: str | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {**super().get_config(), **self._annotate_config({"default_merchant_id": self.default_merchant_id})}


class GoogleMerchantListAccounts(_GoogleMerchantTool):
    name: str = "google_merchant_list_accounts"
    description: str | None = (
        "List the Merchant Center accounts the authenticated user can access, or the sub-accounts of an advanced one."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_accounts(
            max_results: int = _max_results("accounts", 500),
            page_token: str | None = _page_token(),
            advanced_account_id: str | None = Field(
                None, description="Return only the sub-accounts of this advanced (multi-client) account"
            ),
        ) -> Any:
            path = "accounts/v1/accounts"
            if advanced_account_id:
                path = f"{path}/{_account_id(advanced_account_id)}:listSubaccounts"
            token = await _resolve_token(self)
            params = {"pageSize": max_results, "pageToken": page_token}
            answer = await _send(token, "GET", path, "the list of accounts", params=params)
            return _page(answer, "accounts", answer.get("accounts", []))

        super().__init__(handler=_list_accounts, **kwargs)


class GoogleMerchantGetAccount(_GoogleMerchantAccountTool):
    name: str = "google_merchant_get_account"
    description: str | None = "Get Merchant Center account details."
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _get_account(
            merchant_id: str | None = _merchant_id(),
            account_id: str | None = Field(None, description="Sub-account ID (defaults to merchant_id)"),
        ) -> Any:
            account = _account_id(account_id) if account_id else _resolve_merchant_id(self, merchant_id)
            token = await _resolve_token(self)
            return await _send(token, "GET", f"accounts/v1/accounts/{account}", f"the account {account}")

        super().__init__(handler=_get_account, **kwargs)


class GoogleMerchantListAccountIssues(_GoogleMerchantAccountTool):
    name: str = "google_merchant_list_account_issues"
    description: str | None = (
        "List the problems of a Merchant Center account itself, such as a suspension or an unverified website, with "
        "the destinations and countries they affect. Sub-accounts are asked one by one. For the problems of a product "
        "use google_merchant_get_product_status."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_account_issues(
            merchant_id: str | None = _merchant_id(),
            language_code: str | None = Field(None, description="Language of the texts, e.g. es-ES. en-US by default"),
            max_results: int = _max_results("issues", 100, 50),
            page_token: str | None = _page_token(),
        ) -> Any:
            merchant = _resolve_merchant_id(self, merchant_id)
            token = await _resolve_token(self)
            params = {"pageSize": max_results, "pageToken": page_token, "languageCode": language_code}
            path = f"accounts/v1/accounts/{merchant}/issues"
            answer = await _send(token, "GET", path, f"the account {merchant}", params=params)
            return _page(answer, "accountIssues", answer.get("accountIssues", []))

        super().__init__(handler=_list_account_issues, **kwargs)


async def _products(tool: Any, merchant_id: str | None, max_results: int, page_token: str | None) -> dict[str, Any]:
    merchant = _resolve_merchant_id(tool, merchant_id)
    token = await _resolve_token(tool)
    params = {"pageSize": max_results, "pageToken": page_token}
    path = f"products/v1/accounts/{merchant}/products"
    return await _send(token, "GET", path, f"the account {merchant}", params=params)


async def _one_product(tool: Any, product_id: str, merchant_id: str | None) -> dict[str, Any]:
    named, product = _product_id(product_id)
    merchant = _resolve_merchant_id(tool, merchant_id, named)
    token = await _resolve_token(tool)
    path = f"products/v1/accounts/{merchant}/products/{_encoded(product)}"
    return await _send(token, "GET", path, f"the product {product}")


class GoogleMerchantListProducts(_GoogleMerchantAccountTool):
    name: str = "google_merchant_list_products"
    description: str | None = (
        "List products in a Merchant Center account, as Google shows them after its processing. Prices are in "
        "micros: amountMicros 9990000 is 9.99. Their status is in google_merchant_list_product_statuses."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_products(
            merchant_id: str | None = _merchant_id(),
            max_results: int = _max_results("products", 1000),
            page_token: str | None = _page_token(),
        ) -> Any:
            answer = await _products(self, merchant_id, max_results, page_token)
            return _page(answer, "products", [_without(item, "productStatus") for item in answer.get("products", [])])

        super().__init__(handler=_list_products, **kwargs)


class GoogleMerchantGetProduct(_GoogleMerchantAccountTool):
    name: str = "google_merchant_get_product"
    description: str | None = (
        "Get a product from Merchant Center by product ID, with its data source, its status and its issues. "
        "Prices are in micros: amountMicros 9990000 is 9.99."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _get_product(
            product_id: str = _product(),
            merchant_id: str | None = _merchant_id(),
        ) -> Any:
            return _without(await _one_product(self, product_id, merchant_id))

        super().__init__(handler=_get_product, **kwargs)


class GoogleMerchantInsertProduct(_GoogleMerchantAccountTool):
    name: str = "google_merchant_insert_product"
    description: str | None = (
        "Insert a product into Merchant Center, or replace all its data if that data source already has it. If the "
        "product is in another primary data source, it moves to this one. Google shows it after several minutes."
    )
    default_data_source: str | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {**super().get_config(), **self._annotate_config({"default_data_source": self.default_data_source})}

    def __init__(self, **kwargs: Any) -> None:
        async def _insert_product(
            product: dict = Field(
                ...,
                description="Product input, e.g. {'offerId': 'sku123', 'contentLanguage': 'en', 'feedLabel': 'US', "
                "'productAttributes': {'title': 'Mug', 'description': '...', 'link': 'https://...', "
                "'imageLink': 'https://...', 'availability': 'IN_STOCK', 'condition': 'NEW', "
                "'price': {'amountMicros': '9990000', 'currencyCode': 'USD'}, 'gtins': ['9780007350896']}}. "
                "Prices are in micros: 9990000 is 9.99",
            ),
            merchant_id: str | None = _merchant_id(),
            data_source: str | None = Field(
                None,
                description="Data source to write to, by number or name. It must be one with input API, from "
                "google_merchant_list_datafeeds",
            ),
        ) -> Any:
            _check_product(product, _INPUT_FIELDS, _IDENTITY_FIELDS)
            merchant = _resolve_merchant_id(self, merchant_id)
            source = data_source or self.default_data_source
            if not source:
                raise ValueError(
                    "Nothing was sent. The Merchant API needs to know which data source the product goes to: pass "
                    "data_source or set default_data_source on the tool. google_merchant_list_datafeeds lists them; "
                    "use one with input API. If there is none, google_merchant_create_data_source creates it."
                )
            token = await _resolve_token(self)
            answer = await _send(
                token,
                "POST",
                f"products/v1/accounts/{merchant}/productInputs:insert",
                f"the product {product['offerId']}",
                params={"dataSource": _data_source(merchant, source)},
                body=product,
                write=True,
            )
            return _without(answer)

        super().__init__(handler=_insert_product, **kwargs)


class GoogleMerchantUpdateProduct(_GoogleMerchantAccountTool):
    name: str = "google_merchant_update_product"
    description: str | None = (
        "Update attributes of an existing Merchant Center product. Attributes left out keep their value. "
        "Google shows the change after several minutes."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_product(
            product_id: str = _product(),
            product: dict = Field(
                ...,
                description="Attributes to change, e.g. {'productAttributes': {'availability': 'OUT_OF_STOCK', "
                "'price': {'amountMicros': '9990000', 'currencyCode': 'USD'}}}. Prices are in micros: 9990000 is "
                "9.99. An attribute set to null is removed. customAttributes, a list of name and value, works too",
            ),
            merchant_id: str | None = _merchant_id(),
            data_source: str | None = Field(
                None,
                description="Data source to change it in, by number or name, with input API. By default, the primary "
                "one the product is in, which Google only knows some minutes after inserting it",
            ),
        ) -> Any:
            _check_product(product, _UPDATE_FIELDS)
            body, mask = _changes(product)
            named, plain = _product_id(product_id)
            merchant = _resolve_merchant_id(self, merchant_id, named)
            source = _data_source(merchant, data_source) if data_source else None
            token = await _resolve_token(self)
            answer = await _send(
                token,
                "PATCH",
                f"products/v1/accounts/{merchant}/productInputs/{_encoded(plain)}",
                f"the product {plain}",
                params={"dataSource": source or await _own_data_source(token, merchant, plain), "updateMask": mask},
                body=body,
                write=True,
            )
            return _without(answer)

        super().__init__(handler=_update_product, **kwargs)


class GoogleMerchantDeleteProduct(_GoogleMerchantAccountTool):
    name: str = "google_merchant_delete_product"
    description: str | None = "Delete a product from Merchant Center. Google stops showing it after several minutes."

    def __init__(self, **kwargs: Any) -> None:
        async def _delete_product(
            product_id: str = _product(),
            merchant_id: str | None = _merchant_id(),
            data_source: str | None = Field(
                None,
                description="Data source to delete it from, by number or name. By default, the primary one the product "
                "is in, which Google only knows some minutes after inserting it. From a supplemental one, only what "
                "that one adds is deleted",
            ),
        ) -> Any:
            named, plain = _product_id(product_id)
            merchant = _resolve_merchant_id(self, merchant_id, named)
            source = _data_source(merchant, data_source) if data_source else None
            token = await _resolve_token(self)
            source = source or await _own_data_source(token, merchant, plain)
            await _send(
                token,
                "DELETE",
                f"products/v1/accounts/{merchant}/productInputs/{_encoded(plain)}",
                f"the product {plain}",
                params={"dataSource": source},
                write=True,
            )
            return {"deleted": True, "productId": plain, "dataSource": source}

        super().__init__(handler=_delete_product, **kwargs)


class GoogleMerchantListProductStatuses(_GoogleMerchantAccountTool):
    name: str = "google_merchant_list_product_statuses"
    description: str | None = (
        "List product statuses and issues in Merchant Center: where each product is approved, pending or disapproved, "
        "and why. To find only the disapproved ones use google_merchant_run_report_query."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_product_statuses(
            merchant_id: str | None = _merchant_id(),
            max_results: int = _max_results("statuses", 1000),
            page_token: str | None = _page_token(),
        ) -> Any:
            answer = await _products(self, merchant_id, max_results, page_token)
            return _page(answer, "productStatuses", [_status(item) for item in answer.get("products", [])])

        super().__init__(handler=_list_product_statuses, **kwargs)


class GoogleMerchantGetProductStatus(_GoogleMerchantAccountTool):
    name: str = "google_merchant_get_product_status"
    description: str | None = "Get status and issues for a specific Merchant Center product."
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _get_product_status(
            product_id: str = _product(),
            merchant_id: str | None = _merchant_id(),
        ) -> Any:
            return _status(await _one_product(self, product_id, merchant_id))

        super().__init__(handler=_get_product_status, **kwargs)


class GoogleMerchantListLocalInventory(_GoogleMerchantAccountTool):
    name: str = "google_merchant_list_local_inventory"
    description: str | None = (
        "List the stores that sell a product, with its price, availability and quantity in each one. "
        "Prices are in micros: amountMicros 9990000 is 9.99."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_local_inventory(
            product_id: str = _product(),
            merchant_id: str | None = _merchant_id(),
            max_results: int = _max_results("stores", 25_000),
            page_token: str | None = _page_token(),
        ) -> Any:
            named, product = _product_id(product_id)
            merchant = _resolve_merchant_id(self, merchant_id, named)
            token = await _resolve_token(self)
            params = {"pageSize": max_results, "pageToken": page_token}
            path = f"inventories/v1/accounts/{merchant}/products/{_encoded(product)}/localInventories"
            answer = await _send(token, "GET", path, f"the product {product}", params=params)
            stores = [
                {"storeCode": item.get("storeCode"), **(item.get("localInventoryAttributes") or {})}
                for item in answer.get("localInventories", [])
            ]
            return _page(answer, "localInventories", stores)

        super().__init__(handler=_list_local_inventory, **kwargs)


class GoogleMerchantListDatafeeds(_GoogleMerchantAccountTool):
    name: str = "google_merchant_list_datafeeds"
    description: str | None = (
        "List the data sources (formerly datafeeds) of a Merchant Center account: files, API, Merchant Center itself. "
        "Products can only be written to those with input API."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_datafeeds(
            merchant_id: str | None = _merchant_id(),
            max_results: int = _max_results("data sources", 1000),
            page_token: str | None = _page_token(),
        ) -> Any:
            merchant = _resolve_merchant_id(self, merchant_id)
            token = await _resolve_token(self)
            params = {"pageSize": max_results, "pageToken": page_token}
            path = f"datasources/v1/accounts/{merchant}/dataSources"
            answer = await _send(token, "GET", path, f"the account {merchant}", params=params)
            return _page(answer, "dataSources", [_shown_data_source(item) for item in answer.get("dataSources", [])])

        super().__init__(handler=_list_datafeeds, **kwargs)


class GoogleMerchantGetDatafeed(_GoogleMerchantAccountTool):
    name: str = "google_merchant_get_datafeed"
    description: str | None = "Get a Merchant Center data source (formerly datafeed) by ID."
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _get_datafeed(
            datafeed_id: str = Field(
                ..., description="Data source ID, or its full name, from google_merchant_list_datafeeds"
            ),
            merchant_id: str | None = _merchant_id(),
        ) -> Any:
            match = _DATA_SOURCE.fullmatch(str(datafeed_id).strip())
            merchant = _resolve_merchant_id(self, merchant_id, match and match.group(1))
            source = _data_source(merchant, datafeed_id)
            token = await _resolve_token(self)
            return _shown_data_source(
                await _send(token, "GET", f"datasources/v1/{source}", f"the data source {source}")
            )

        super().__init__(handler=_get_datafeed, **kwargs)


class GoogleMerchantCreateDataSource(_GoogleMerchantAccountTool):
    name: str = "google_merchant_create_data_source"
    description: str | None = (
        "Create a primary data source to insert products into. Google no longer creates one with the first product. "
        "Each call creates another, so look in google_merchant_list_datafeeds first."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_data_source(
            display_name: str = Field(..., min_length=1, description="Name shown in Merchant Center"),
            countries: list[str] | None = Field(
                None,
                description="Countries its products are shown in by default, e.g. ['US']. Without them, each product "
                "says it in its shipping attribute",
            ),
            content_language: str | None = Field(
                None, description="Take only products in this language, e.g. en. Goes with feed_label"
            ),
            feed_label: str | None = Field(
                None, description="Take only products with this feed label, e.g. US. Goes with content_language"
            ),
            merchant_id: str | None = _merchant_id(),
        ) -> Any:
            if bool(content_language) != bool(feed_label):
                raise ValueError("Pass content_language and feed_label together, or neither to take any product.")
            merchant = _resolve_merchant_id(self, merchant_id)
            given = {"countries": countries, "contentLanguage": content_language, "feedLabel": feed_label}
            primary = {name: value for name, value in given.items() if value}
            token = await _resolve_token(self)
            return await _send(
                token,
                "POST",
                f"datasources/v1/accounts/{merchant}/dataSources",
                f"the data source {display_name}",
                body={"displayName": display_name, "primaryProductDataSource": primary},
                write=True,
            )

        super().__init__(handler=_create_data_source, **kwargs)


class GoogleMerchantListPromotions(_GoogleMerchantAccountTool):
    name: str = "google_merchant_list_promotions"
    description: str | None = (
        "List the promotions of a Merchant Center account with their dates, discount, conditions and status in each "
        "destination. Amounts are in micros: amountMicros 9990000 is 9.99."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_promotions(
            merchant_id: str | None = _merchant_id(),
            max_results: int = _max_results("promotions", 250, 50),
            page_token: str | None = _page_token(),
        ) -> Any:
            merchant = _resolve_merchant_id(self, merchant_id)
            token = await _resolve_token(self)
            params = {"pageSize": max_results, "pageToken": page_token}
            path = f"promotions/v1/accounts/{merchant}/promotions"
            answer = await _send(token, "GET", path, f"the account {merchant}", params=params)
            return _page(answer, "promotions", answer.get("promotions", []))

        super().__init__(handler=_list_promotions, **kwargs)


class GoogleMerchantGetPerformanceReport(_GoogleMerchantAccountTool):
    name: str = "google_merchant_get_performance_report"
    description: str | None = (
        "Get clicks, impressions and conversions of the products of a Merchant Center account between two dates, in "
        "total or grouped by product, day, brand, country and so on. Groups with no activity are left out."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _get_performance_report(
            start_date: date = Field(..., description="First day, YYYY-MM-DD, in the time zone of the account"),
            end_date: date = Field(..., description="Last day, included, YYYY-MM-DD"),
            metrics: list[Metric] = Field(
                ["clicks", "impressions", "click_through_rate"],
                min_length=1,
                description="Figures to return. Google only gives conversions for free listings. conversion_value is "
                "in micros and comes in rows of its own, one per currency",
            ),
            group_by: list[Segment] | None = Field(
                None, description="Return a row for each value of these. Without it, one row with the totals"
            ),
            marketing_method: Literal["ADS", "ORGANIC", "AFFILIATE"] | None = Field(
                None, description="Only ads, only free listings (ORGANIC) or only affiliates"
            ),
            offer_ids: list[str] | None = Field(None, description="Only these products, by offerId, e.g. ['sku123']"),
            order_by: Metric | Segment | None = Field(
                None, description="Sort by this. It has to be in metrics or group_by"
            ),
            descending: bool = Field(True, description="Sort from highest to lowest"),
            merchant_id: str | None = _merchant_id(),
            max_results: int = _max_results("rows", 1000, 100),
            page_token: str | None = _page_token(),
        ) -> Any:
            if start_date > end_date:
                raise ValueError(f"The dates are the wrong way round: {start_date} is after {end_date}.")
            fields = list(dict.fromkeys([*(group_by or []), *metrics]))
            if order_by and order_by not in fields:
                raise ValueError(f"To sort by {order_by}, include it in metrics or group_by.")
            conditions = [f"date BETWEEN '{start_date}' AND '{end_date}'"]
            if marketing_method:
                conditions.append(f"marketing_method = '{marketing_method}'")
            if offer_ids:
                conditions.append(f"offer_id IN ({', '.join(_text(offer) for offer in offer_ids)})")
            query = f"SELECT {', '.join(fields)} FROM product_performance_view WHERE {' AND '.join(conditions)}"
            if order_by:
                query += f" ORDER BY {order_by} {'DESC' if descending else 'ASC'}"
            return await _report(self, merchant_id, query, max_results, page_token)

        super().__init__(handler=_get_performance_report, **kwargs)


class GoogleMerchantRunReportQuery(_GoogleMerchantAccountTool):
    name: str = "google_merchant_run_report_query"
    description: str | None = (
        "Run a query in Merchant Center Query Language, similar to SQL, over the reports of an account. Tables: "
        "product_view (current products; SELECT must include id), price_competitiveness_product_view, price_insights_product_view, "
        "best_sellers_product_cluster_view, best_sellers_brand_view, competitive_visibility_competitor_view, "
        "competitive_visibility_top_merchant_view, competitive_visibility_benchmark_view, non_product_performance_view "
        "and product_performance_view, which has google_merchant_get_performance_report. No SELECT *, OR or JOIN. "
        "Example, disapproved products: SELECT id, offer_id, title FROM product_view WHERE "
        "aggregated_reporting_context_status = 'NOT_ELIGIBLE_OR_DISAPPROVED'"
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _run_report_query(
            query: str = Field(..., min_length=1, description="The query. Field names are in snake_case"),
            merchant_id: str | None = _merchant_id(),
            max_results: int = _max_results("rows", 1000, 100),
            page_token: str | None = _page_token(),
        ) -> Any:
            return await _report(self, merchant_id, query, max_results, page_token)

        super().__init__(handler=_run_report_query, **kwargs)
