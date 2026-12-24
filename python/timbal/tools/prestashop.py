"""PrestaShop tools over the shop's Webservice API (``<shop>/api``): catalog, stock, customers and orders.

Connection, first match wins for each value:

- Tool fields ``api_key`` and ``shop_url``.
- ``Integration("prestashop")`` credentials ``api_key`` and ``shop_url``.
- Env ``PRESTASHOP_API_KEY`` and ``PRESTASHOP_SHOP_URL``, read only without an integration, so a server's
  settings never complete someone else's connection.

``shop_url`` is the address of the shop, with its folder if it has one (``https://example.com/prestashop``). It is
never an argument of a tool: the key goes to the configured shop only, in the ``Authorization`` header, and
redirects are not followed. The key is created in the back office (Advanced Parameters > Webservice), where each
resource and method is granted separately. Those grants are the permission boundary.

What differs between versions, from the documentation (https://devdocs.prestashop-project.org/9/webservice/) and
the Webservice source:

- Writes are XML in every version. Reads are asked in XML too: the JSON form is broken in 1.7.0 on PHP 7, and since
  8.0 it leaves out of a single record every field that is ``0`` or empty.
- ``PATCH`` exists since 8.0. On 1.7 an update reads the whole record and sends it back with ``PUT``, which blanks
  whatever it leaves out. Something else changing the same record in between is overwritten.

PrestaShop 9 also ships an Admin API (OAuth, ``/admin-api``). It is a different API and these tools do not use it.

Reading tools declare ``read_only``. The others change the shop.
"""

import base64
import os
import re
import secrets
import unicodedata
import xml.etree.ElementTree as ET
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ..core.tool import Tool
from ..errors import CredentialNotAvailable
from ..platform.integrations import Integration
from ._address import login_address, origin

if TYPE_CHECKING:
    import httpx

_PROVIDER = "PrestaShop"
_KEYS_PAGE = "Advanced Parameters > Webservice"
_MAX_MESSAGE = 1_000

#: Fields that open an account, an order or a conversation to whoever holds them. Never returned nor searched by.
_PRIVATE_FIELDS = frozenset({"passwd", "secure_key", "reset_password_token", "token"})

#: Resources the generic readers refuse, and why.
_UNREADABLE = {
    "configurations": "it holds the shop's settings, credentials of its modules included",
    "translated_configurations": "it holds the shop's settings, credentials of its modules included",
    "images": "it answers with image files, not records",
    "search": "it does not answer with records; filter the resource itself",
}

#: PrestaShop's error code for a method it does not know: PATCH, before 8.0.
_UNKNOWN_METHOD = 23

#: Fields a PUT may not send back although nothing in the record says so.
_COMPUTED_FIELDS = frozenset({"level_depth"})

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_RESOURCE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_INTERVAL_BOUND = re.compile(r"[\d.:\-\s]+")
#: Characters XML 1.0 cannot carry, escaped or not.
_NOT_XML = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")

_PRODUCT_FIELDS = ("id", "name", "reference", "ean13", "price", "active", "id_category_default", "id_manufacturer")
_CATEGORY_FIELDS = ("id", "name", "id_parent", "level_depth", "active", "position")
_CUSTOMER_FIELDS = ("id", "firstname", "lastname", "email", "company", "active", "id_default_group", "date_add")
_ORDER_FIELDS = (
    "id",
    "reference",
    "id_customer",
    "current_state",
    "payment",
    "total_paid",
    "id_currency",
    "valid",
    "date_add",
)
_ORDER_STATE_FIELDS = ("id", "name", "paid", "shipped", "delivery", "invoice", "send_email", "deleted")

LocalizedText = dict[str, str]


class PrestaShopError(ValueError):
    """The shop refused a request, or what answered is not a PrestaShop Webservice."""

    def __init__(self, message: str, *, status: int | None = None, codes: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.status = status
        self.codes = codes


class PrestaShopFilter(BaseModel):
    """One condition on a field. Conditions on several fields must all hold."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(description="Field of the resource, e.g. 'id_customer'.")
    op: Literal[
        "equals",
        "not_equals",
        "any_of",
        "contains",
        "starts_with",
        "ends_with",
        "greater_than",
        "less_than",
        "between",
    ] = Field("equals", description="'any_of' and 'between' take a list; 'between' takes two and includes both.")
    value: str | int | float | list[str | int | float] = Field(description="Value to compare with. Text ignores case.")


class _Answer(NamedTuple):
    status: int
    version: str | None
    root: ET.Element | None
    """The ``<prestashop>`` element, or None when the body is something else."""


class _Connection(NamedTuple):
    api: str
    key: str

    def scrub(self, text: str) -> str:
        """`text` without the key, as it is or as the login header carries it."""
        for secret in (self.key, base64.b64encode(f"{self.key}:".encode()).decode()):
            text = text.replace(secret, "[key]")
        return text


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


def _secret(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    return (str(value).strip() or None) if value is not None else None


def _api_address(shop_url: str) -> str:
    """``https://example.com/prestashop`` -> ``https://example.com/prestashop/api``.

    The message never repeats `shop_url`: PrestaShop documents a form of it that carries the key.
    """
    import httpx

    expected = "PrestaShop shop_url must be the address of the shop, such as https://example.com/prestashop"
    try:
        url = httpx.URL(login_address(None, shop_url, provider=_PROVIDER) or "")
    except httpx.InvalidURL:
        raise ValueError(f"{expected}.") from None
    if url.userinfo or url.query or url.fragment:
        raise ValueError(f"{expected}, with nothing else in it. The key goes in api_key.")
    if url.scheme not in ("https", "http") or not url.raw_host:
        raise ValueError(f"{expected}.")
    path = url.raw_path.decode("ascii").rstrip("/")
    return f"{origin(url)}{path.removesuffix('/api')}/api"


async def _connect(tool: Any) -> _Connection:
    given: dict[str, Any] = {}
    env_vars: dict[str, str] = {}
    if isinstance(tool.integration, Integration):
        given = await tool.integration.resolve()
    else:
        env_vars = {"api_key": "PRESTASHOP_API_KEY", "shop_url": "PRESTASHOP_SHOP_URL"}
    found = {
        name: _secret(getattr(tool, name)) or _secret(given.get(name)) or _secret(os.getenv(env_vars.get(name, "")))
        for name in ("api_key", "shop_url")
    }
    missing = [name for name, value in found.items() if not value]
    if missing:
        error = CredentialNotAvailable(
            _PROVIDER, missing=missing, env_vars=[env_vars[name] for name in missing if name in env_vars]
        )
        # That error lets the platform run the tool with a connection of its own: never when this one names a shop
        # or a key, which would then be another shop.
        raise error if len(missing) == len(found) and not given else ValueError(str(error))
    return _Connection(api=_api_address(str(found["shop_url"])), key=str(found["api_key"]))


def _shop(tool: Any, shop_id: int | None) -> int | None:
    """The shop to work on. The tool's own `shop_id` can be repeated by the argument, not changed."""
    if tool.shop_id is None:
        return shop_id
    if shop_id not in (None, tool.shop_id):
        raise ValueError(f"This tool only works on shop {tool.shop_id}, not on shop {shop_id}.")
    return tool.shop_id


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


def _parse(content: bytes) -> ET.Element | None:
    """The ``<prestashop>`` element of a body. PrestaShop copies texts as they are stored, stray control characters
    included, which would make the whole answer unreadable."""
    try:
        root = ET.fromstring(_NOT_XML.sub("", content.decode("utf-8", "replace")).strip().encode())
    except ET.ParseError:
        return None
    return root if root.tag == "prestashop" else None


def _reported(root: ET.Element | None) -> list[tuple[int | None, str]]:
    """The errors PrestaShop lists in its answer, as (code, message)."""
    errors = root.iterfind("errors/error") if root is not None else ()
    found = [((error.findtext("code") or "").strip(), (error.findtext("message") or "").strip()) for error in errors]
    return [(int(code) if code.isdigit() else None, message) for code, message in found]


def _moved_to(response: "httpx.Response") -> str:
    """The shop address a redirect points to, without what may follow it."""
    import httpx

    try:
        target = response.url.join(response.headers.get("location", ""))
        path = target.raw_path.decode("ascii").split("?")[0]
        return f"{origin(target)}{path.split('/api')[0].rstrip('/')}"
    except (httpx.InvalidURL, UnicodeDecodeError):
        return "another address"


def _check(connection: _Connection, response: "httpx.Response", root: ET.Element | None, what: str) -> None:
    """Raise what went wrong, in words that say how to fix it. `what` names the record or resource asked for."""
    status = response.status_code
    reported = _reported(root)
    if status < 300 and not reported:
        return

    codes = tuple(code for code, _ in reported if code is not None)
    # A body PrestaShop cannot parse comes back whole in its message, with whatever the record holds.
    detail = "; ".join(message.split("Original XML")[0].strip() for _, message in reported if message)
    if 300 <= status < 400:
        message = (
            f"The shop at {connection.api} redirects to {_moved_to(response)}, and the key is not sent along. "
            "Set shop_url to the address the shop itself uses. With several shops, check that shop_id has a URL."
        )
    elif status == 401 and not reported:
        message = (
            "The shop asked for a key as if none had been sent. Check api_key; if it is right, the web server is "
            "probably dropping the Authorization header (on Apache, set 'CGIPassAuth On')."
        )
    elif status in (401, 403):
        message = f"The shop refused the key: {detail or 'no reason given'}. Check it in {_KEYS_PAGE}."
    elif status == 404 and not reported and root is None and response.content.strip():
        message = (
            f"There is no PrestaShop Webservice at {connection.api}. Check shop_url, and that the web server "
            "rewrites /api to PrestaShop."
        )
    elif status == 404:
        message = f"{what} was not found in the shop{f': {detail}' if detail else ''}."
    elif status == 405 and not reported:
        message = f"The web server at {connection.api} does not let the {response.request.method} method through."
    elif status == 405 and _UNKNOWN_METHOD not in codes:
        message = (
            f"The key may not do this: {detail or 'method not allowed'}. Grant it in {_KEYS_PAGE}, "
            "if PrestaShop allows it for that resource."
        )
    elif status == 503:
        message = f"The shop is not answering requests (HTTP 503): {detail or 'it may be in maintenance'}."
    else:
        message = f"PrestaShop refused the request for {what} (HTTP {status}): {detail or 'no reason given'}"
    message = connection.scrub(message)
    if len(message) > _MAX_MESSAGE:
        message = f"{message[:_MAX_MESSAGE]}..."
    raise PrestaShopError(message, status=status, codes=codes)


async def _send(
    connection: _Connection,
    method: str,
    path: str,
    what: str,
    *,
    params: dict[str, str] | None = None,
    body: bytes | None = None,
) -> _Answer:
    import httpx

    headers = {"Content-Type": "application/xml; charset=utf-8"} if body is not None else {}
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=10.0), auth=httpx.BasicAuth(connection.key, "")
        ) as client:
            response = await client.request(
                method, f"{connection.api}/{path}", params=params, content=body, headers=headers
            )
    except httpx.RequestError as exc:
        reason = connection.scrub(f"{type(exc).__name__}: {exc}".rstrip(": "))
        message = f"Could not reach the shop at {connection.api} ({reason})."
        if method != "GET" and not isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
            message = (
                f"The connection to the shop at {connection.api} failed before it answered ({reason}). "
                f"The change to {what} may have been made: read it before trying again."
            )
        raise PrestaShopError(message) from None
    root = _parse(response.content)
    _check(connection, response, root, what)
    # A deletion answers with an empty body. Anything else always answers with XML.
    if root is None and (method != "DELETE" or response.content.strip()):
        message = (
            f"The answer from {connection.api} is not what a PrestaShop Webservice sends. Check shop_url, that the "
            "web server rewrites /api to PrestaShop, and that PHP errors are not displayed."
        )
        if method != "GET":
            message = f"{message} The change to {what} may have been made: read it before trying again."
        raise PrestaShopError(message, status=response.status_code)
    return _Answer(response.status_code, response.headers.get("PSWS-Version"), root)


def _record(element: ET.Element, *, flat: bool = False) -> dict[str, Any]:
    """A record without its private fields. Texts come as ``{language id: text}``, the way writes take them, or as
    plain text when `flat` (only one language was asked for)."""
    record: dict[str, Any] = {}
    for field in element:
        if field.tag in _PRIVATE_FIELDS:
            continue
        if field.tag == "associations":
            record[field.tag] = {
                linked.tag: [{part.tag: part.text or "" for part in item} for item in linked] for linked in field
            }
        elif translations := field.findall("language"):
            texts = {language.get("id", ""): language.text or "" for language in translations}
            record[field.tag] = next(iter(texts.values())) if flat else texts
        else:
            record[field.tag] = field.text or ""
    if str(record.get("id", "")).isdigit():
        record["id"] = int(record["id"])
    return record


def _content(answer: _Answer, what: str) -> ET.Element:
    """What the ``<prestashop>`` element carries: a record, or a list of them."""
    if answer.root is None or not len(answer.root):
        raise PrestaShopError(f"The shop answered nothing about {what}.", status=answer.status)
    return answer.root[0]


def _params(shop_id: int | None, **params: str) -> dict[str, str]:
    return params | ({"id_shop": str(shop_id)} if shop_id is not None else {})


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _plain(value: Any) -> str:
    """A value as PrestaShop writes it: booleans as 1 or 0, and numbers without an exponent."""
    if isinstance(value, bool):
        return str(int(value))
    return format(Decimal(str(value)), "f") if isinstance(value, float) else str(value)


def _filter_text(value: Any, *also_refused: str) -> str:
    """`value` as a filter takes it. The syntax has no escape, and PrestaShop ignores a filter it cannot read."""
    text = _plain(value)
    refused = [char for char in ("[", "]", "\n", "\r", *also_refused) if char in text]
    if not text.strip() or refused:
        problem = f"cannot contain {refused[0]!r}" if refused else "cannot be empty"
        raise ValueError(f"A PrestaShop filter value {problem}.")
    return text


def _between(low: Any, high: Any) -> str:
    bounds = [_filter_text(low), _filter_text(high)]
    if not all(_INTERVAL_BOUND.fullmatch(bound) for bound in bounds):
        raise ValueError("A PrestaShop interval takes numbers or dates (YYYY-MM-DD HH:MM:SS).")
    return f"[{bounds[0]},{bounds[1]}]"


def _any_of(values: Any) -> str:
    texts = [_filter_text(value, "|") for value in values]
    # Alone in brackets, "1,5" would be read as an interval.
    return f"[{'|'.join(texts)}]" if len(texts) > 1 else texts[0]


def _condition(condition: PrestaShopFilter) -> str:
    """A condition in the Webservice's filter syntax."""
    values = condition.value if isinstance(condition.value, list) else [condition.value]
    if not values:
        raise ValueError(f"The filter on {condition.field!r} has no value.")
    if condition.op == "any_of":
        return _any_of(values)
    if condition.op == "not_equals":
        return f"![{'|'.join(_filter_text(value, '|') for value in values)}]"
    if condition.op == "between":
        if len(values) != 2:
            raise ValueError(f"The filter on {condition.field!r} takes two values: the lowest and the highest.")
        return _between(*values)
    if len(values) != 1:
        raise ValueError(f"The filter on {condition.field!r} takes one value. Use 'any_of' for several.")
    text = _filter_text(values[0])
    forms = {
        "equals": text,
        "contains": f"%[{text}]%",
        "starts_with": f"[{text}]%",
        "ends_with": f"%[{text}]",
        "greater_than": f">[{text}]",
        "less_than": f"<[{text}]",
    }
    return forms[condition.op]


def _field_name(name: str) -> str:
    if not _NAME.fullmatch(name):
        raise ValueError(f"{name!r} is not a field name.")
    if name in _PRIVATE_FIELDS:
        raise ValueError(f"The field {name!r} is private and these tools do not read it.")
    return name


def _date_time(value: str, *, end: bool = False) -> str:
    """An ISO date as the shop stores it. As the end of a range, a day alone means until its last second."""
    try:
        moment = datetime.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(f"{value!r} is not a date. Use YYYY-MM-DD or YYYY-MM-DD HH:MM:SS.") from None
    if moment.tzinfo is not None:
        raise ValueError("PrestaShop dates are in the shop's own time zone. Leave the offset out.")
    if end and len(value.strip()) <= 10:
        moment = moment.replace(hour=23, minute=59, second=59)
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def _dates(since: str | None, until: str | None) -> str | None:
    if since is None and until is None:
        return None
    low = _date_time(since) if since is not None else "1970-01-01 00:00:00"
    high = _date_time(until, end=True) if until is not None else "9999-12-31 23:59:59"
    if low > high:  # PrestaShop would swap them
        raise ValueError(f"The dates are the wrong way round: {low} is after {high}.")
    return _between(low, high)


async def _list(
    tool: Any,
    resource: str,
    *,
    filters: dict[str, str | None] | None = None,
    fields: tuple[str, ...] | list[str] | None = None,
    sort: tuple[str, ...] | list[str] = ("id_ASC",),
    limit: int,
    offset: int,
    shop_id: int | None,
    language_id: int | None = None,
) -> dict[str, Any]:
    """A page of a resource. PrestaShop gives no total, so one more record is read to know if there are others."""
    params = {"display": "full", "sort": f"[{','.join(sort)}]", "limit": f"{offset},{limit + 1}"}
    if fields is not None:
        params["display"] = f"[{','.join(dict.fromkeys(_field_name(name) for name in ('id', *fields)))}]"
    if language_id is not None:
        params["language"] = str(language_id)
    active = {_field_name(name): value for name, value in (filters or {}).items() if value is not None}
    params |= {f"filter[{name}]": value for name, value in active.items()}
    if any(name.startswith(("date_add", "date_upd")) for name in (*active, *sort)):
        params["date"] = "1"  # without it PrestaShop refuses to filter or sort by these two

    shop = _shop(tool, shop_id)
    connection = await _connect(tool)
    answer = await _send(connection, "GET", resource, resource, params=_params(shop, **params))
    records = [_record(element, flat=language_id is not None) for element in _content(answer, resource)]
    has_more = len(records) > limit
    items = records[:limit]
    return {
        "items": items,
        "count": len(items),
        "has_more": has_more,
        "next_offset": offset + limit if has_more else None,
    }


async def _fetch(
    connection: _Connection, resource: str, record_id: int, *, shop_id: int | None, language_id: int | None = None
) -> dict[str, Any]:
    params = {"language": str(language_id)} if language_id is not None else {}
    what = f"{resource}/{record_id}"
    answer = await _send(connection, "GET", what, what, params=_params(shop_id, **params))
    return _record(_content(answer, what), flat=language_id is not None)


async def _get(tool: Any, resource: str, record_id: int, shop_id: int | None, language_id: int | None = None) -> Any:
    shop = _shop(tool, shop_id)
    return await _fetch(await _connect(tool), resource, record_id, shop_id=shop, language_id=language_id)


def _readable(resource: str) -> str:
    if not _RESOURCE.fullmatch(resource):
        raise ValueError(f"{resource!r} is not a resource name.")
    if resource in _UNREADABLE:
        raise ValueError(f"The resource {resource!r} cannot be read with this tool: {_UNREADABLE[resource]}.")
    return resource


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _xml_text(name: str, value: Any) -> str:
    text = _plain(value)
    if _NOT_XML.search(text):
        raise ValueError(f"{name} contains a control character, which PrestaShop cannot receive.")
    return text


def _document(node: str, values: dict[str, Any], links: dict[str, tuple[str, list[int]]] | None = None) -> bytes:
    """The XML of a record. `links` are its associations: ``{"categories": ("category", [2, 5])}``."""
    root = ET.Element("prestashop")
    record = ET.SubElement(root, node)
    for name, value in values.items():
        element = ET.SubElement(record, name)
        if isinstance(value, dict):
            for language, text in value.items():
                ET.SubElement(element, "language", id=str(language)).text = _xml_text(name, text)
        else:
            element.text = _xml_text(name, value)
    if links:
        associations = ET.SubElement(record, "associations")
        for name, (item, ids) in links.items():
            linked = ET.SubElement(associations, name)
            for linked_id in ids:
                ET.SubElement(ET.SubElement(linked, item), "id").text = str(linked_id)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _changes(**values: Any) -> dict[str, Any]:
    """The values given, with every translation under a language id."""
    given = {name: value for name, value in values.items() if value is not None}
    for name, value in given.items():
        if isinstance(value, dict) and not (value and all(re.fullmatch(r"[1-9]\d*", str(key)) for key in value)):
            raise ValueError(f"{name} takes texts by language id, such as {{'1': 'Mug'}}. The ids are in 'languages'.")
    return given


async def _in_every_language(
    connection: _Connection, resource: str, values: dict[str, Any], texts: tuple[str, ...], shop_id: int | None
) -> dict[str, Any]:
    """`values` with each plain text of `texts` repeated for every language of the shop.

    The languages come from the blank form of the resource, so the key needs no access to `languages`.
    """
    plain = [name for name in texts if isinstance(values.get(name), str)]
    if not plain:
        return values
    answer = await _send(connection, "GET", resource, resource, params=_params(shop_id, schema="blank"))
    found = [element.get("id") for element in _content(answer, resource).iter("language")]
    languages = list(dict.fromkeys(language for language in found if language))
    if not languages:
        raise PrestaShopError(
            f"The languages of the shop could not be read from {connection.api}. Give the texts by language id."
        )
    return values | {name: dict.fromkeys(languages, values[name]) for name in plain}


async def _check_email(
    connection: _Connection, email: str, shop_id: int | None, customer_id: int | None = None
) -> None:
    """Refuse an email that belongs to another account. Not every 1.7 checks it, and two accounts would share it."""
    params = _params(shop_id, display="[id]", limit="5")
    params |= {"filter[email]": _filter_text(email), "filter[is_guest]": "0"}
    answer = await _send(connection, "GET", "customers", "customers", params=params)
    found = [_record(element).get("id") for element in _content(answer, "customers")]
    others = [found_id for found_id in found if found_id != customer_id]
    if others:
        raise ValueError(f"That email already belongs to customer {others[0]}.")


def _slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:128]


async def _write(
    connection: _Connection,
    method: str,
    path: str,
    what: str,
    body: bytes,
    shop_id: int | None,
    **params: str,
) -> dict[str, Any]:
    answer = await _send(connection, method, path, what, params=_params(shop_id, **params), body=body)
    return _record(_content(answer, what))


async def _update(
    connection: _Connection,
    resource: str,
    node: str,
    record_id: int,
    values: dict[str, Any],
    shop_id: int | None,
    links: dict[str, tuple[str, list[int]]] | None = None,
) -> dict[str, Any]:
    """Change only `values` of a record: with PATCH, or on 1.7 by sending the whole record back."""
    if not values and not links:
        raise ValueError("Nothing to change: give at least one field.")
    path = f"{resource}/{record_id}"
    try:
        return await _write(
            connection, "PATCH", path, path, _document(node, {"id": record_id, **values}, links), shop_id
        )
    except PrestaShopError as exc:
        if exc.status != 405 or _UNKNOWN_METHOD not in exc.codes:
            raise

    record = _content(await _send(connection, "GET", path, path, params=_params(shop_id)), path)
    current: dict[str, Any] = {}
    for element in record:
        # What has a getter of its own is marked as not filterable. It is not a column of the record, so a PUT
        # without it changes nothing. Sent back, manufacturer_name and quantity are refused, and
        # position_in_category, id_default_image and the like run their setters, which fail or rewrite other rows.
        computed = element.get("notFilterable") == "true" or element.tag in _COMPUTED_FIELDS
        if computed or element.tag in ("id", "associations"):
            continue
        translations = element.findall("language")
        current[element.tag] = (
            {language.get("id", ""): language.text or "" for language in translations}
            if translations
            else element.text or ""
        )
    for name, value in values.items():
        before = current.get(name)
        current[name] = before | value if isinstance(before, dict) and isinstance(value, dict) else value
    body = _document(node, {"id": record_id, **current}, links)
    return await _write(connection, "PUT", path, path, body, shop_id)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _limit() -> Any:
    return Field(20, ge=1, le=200, description="Records to return.")


def _offset() -> Any:
    return Field(0, ge=0, description="Records to skip. Pass next_offset from the previous page.")


def _shop_id() -> Any:
    return Field(None, ge=1, description="Shop to work on, when the installation has several.")


def _language_id() -> Any:
    return Field(
        None,
        ge=1,
        description="Return texts in this language only, as plain text. By default they come as {language id: text}.",
    )


def _identifier(what: str) -> Any:
    return Field(..., ge=1, description=f"Id of the {what}.")


def _text_changes(what: str) -> Any:
    return Field(
        None,
        description=f"New {what} by language id, e.g. {{'1': '...'}}. Languages left out keep theirs. "
        "Language ids are in the 'languages' resource.",
    )


def _new_text(what: str) -> Any:
    return Field(
        None,
        description=f"{what} One text for every language, or texts by language id, the shop's default included.",
    )


class _PrestaShopTool(Tool):
    """Connection fields shared by every PrestaShop tool."""

    integration: Annotated[str, Integration("prestashop")] | None = None
    api_key: SecretStr | None = None
    shop_url: str | None = None
    shop_id: int | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {
            **super().get_config(),
            **self._annotate_config(
                {
                    "integration": self.integration,
                    "api_key": self.api_key,
                    "shop_url": self.shop_url,
                    "shop_id": self.shop_id,
                }
            ),
        }

    def _proxy_params(self, validated_input: dict[str, Any]) -> dict[str, Any]:
        """See base class. The shop this tool is limited to holds there too."""
        return {**validated_input, "shop_id": _shop(self, validated_input.get("shop_id"))}


class _PrestaShopReadTool(_PrestaShopTool):
    """A tool that only sends GET requests."""

    read_only: bool = True


class PrestaShopListAvailableResources(_PrestaShopReadTool):
    name: str = "prestashop_list_available_resources"
    description: str | None = (
        "List the PrestaShop resources the configured key can use, with the methods granted on each, "
        "and the version of the shop. Also checks that the connection works."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_available_resources(shop_id: int | None = _shop_id()) -> Any:
            shop = _shop(self, shop_id)
            connection = await _connect(self)
            answer = await _send(connection, "GET", "", "the list of resources", params=_params(shop))
            api = _content(answer, "its resources")
            methods = ("get", "post", "put", "patch", "delete")
            return {
                "shop_name": api.get("shopName"),
                "version": answer.version,
                "resources": {
                    resource.tag: [method.upper() for method in methods if resource.get(method) == "true"]
                    for resource in api
                },
            }

        super().__init__(handler=_list_available_resources, **kwargs)


class PrestaShopListResource(_PrestaShopReadTool):
    name: str = "prestashop_list_resource"
    description: str | None = (
        "List and filter the records of any PrestaShop resource that has no tool of its own, such as addresses, "
        "carriers, combinations, currencies, languages, manufacturers, order_details, order_payments, "
        "specific_prices, suppliers or tax_rule_groups."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_resource(
            resource: str = Field(..., description="Name of the resource, e.g. 'manufacturers'."),
            filters: list[PrestaShopFilter] | None = Field(
                None, description="Conditions the records must meet, one per field."
            ),
            fields: list[str] | None = Field(None, description="Fields to return. All of them by default."),
            sort_by: str = Field("id", description="Field to sort by."),
            descending: bool = Field(False, description="Sort from highest to lowest."),
            limit: int = _limit(),
            offset: int = _offset(),
            language_id: int | None = _language_id(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            conditions: dict[str, str | None] = {}
            for condition in filters or []:
                if condition.field in conditions:
                    raise ValueError(f"There are two filters on {condition.field!r}. Use 'between' or 'any_of'.")
                conditions[condition.field] = _condition(condition)
            direction = "DESC" if descending else "ASC"
            order = [f"{_field_name(sort_by)}_{direction}"]
            if sort_by != "id":
                order.append(f"id_{direction}")  # equal values must keep their order between pages
            return await _list(
                self,
                _readable(resource),
                filters=conditions,
                fields=fields,
                sort=order,
                limit=limit,
                offset=offset,
                shop_id=shop_id,
                language_id=language_id,
            )

        super().__init__(handler=_list_resource, **kwargs)


class PrestaShopGetResource(_PrestaShopReadTool):
    name: str = "prestashop_get_resource"
    description: str | None = (
        "Get one record, with all its fields, of any PrestaShop resource that has no tool of its own, "
        "such as addresses, carriers, combinations or manufacturers."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_resource(
            resource: str = Field(..., description="Name of the resource, e.g. 'addresses'."),
            record_id: int = _identifier("record"),
            language_id: int | None = _language_id(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            return await _get(self, _readable(resource), record_id, shop_id, language_id)

        super().__init__(handler=_get_resource, **kwargs)


class PrestaShopListProducts(_PrestaShopReadTool):
    name: str = "prestashop_list_products"
    description: str | None = (
        "Search PrestaShop products by name, reference, barcode, main category or status. Prices are without tax. "
        "Quantities are in prestashop_list_stock."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_products(
            name: str | None = Field(None, description="Text the name contains, in any language."),
            reference: str | None = Field(None, description="Exact reference (SKU) of the product."),
            ean13: str | None = Field(None, description="Exact EAN-13 barcode."),
            category_id: int | None = Field(None, ge=1, description="Main category of the product."),
            active: bool | None = Field(None, description="True for products on sale, False for disabled ones."),
            limit: int = _limit(),
            offset: int = _offset(),
            language_id: int | None = _language_id(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            return await _list(
                self,
                "products",
                filters={
                    "name": f"%[{_filter_text(name)}]%" if name is not None else None,
                    "reference": _filter_text(reference) if reference is not None else None,
                    "ean13": _filter_text(ean13) if ean13 is not None else None,
                    "id_category_default": str(category_id) if category_id is not None else None,
                    "active": _filter_text(active) if active is not None else None,
                },
                fields=_PRODUCT_FIELDS,
                limit=limit,
                offset=offset,
                shop_id=shop_id,
                language_id=language_id,
            )

        super().__init__(handler=_list_products, **kwargs)


class PrestaShopGetProduct(_PrestaShopReadTool):
    name: str = "prestashop_get_product"
    description: str | None = (
        "Get a PrestaShop product with all its fields: texts, price without tax, categories, combinations and images. "
        "Its quantity is in prestashop_list_stock."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_product(
            product_id: int = _identifier("product"),
            language_id: int | None = _language_id(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            return await _get(self, "products", product_id, shop_id, language_id)

        super().__init__(handler=_get_product, **kwargs)


class PrestaShopListStock(_PrestaShopReadTool):
    name: str = "prestashop_list_stock"
    description: str | None = (
        "List the available quantities of PrestaShop products, or the products running low. A product with "
        "combinations (sizes, colors) has a row for each, plus the total in id_product_attribute 0."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_stock(
            product_ids: list[int] | None = Field(None, description="Products to look up. All of them by default."),
            less_than: int | None = Field(None, description="Only rows with fewer units than this."),
            limit: int = _limit(),
            offset: int = _offset(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            if product_ids is not None and not product_ids:
                raise ValueError("product_ids is empty. Leave it out to list every product.")
            return await _list(
                self,
                "stock_availables",
                filters={
                    "id_product": _any_of(product_ids) if product_ids is not None else None,
                    "quantity": f"<[{less_than}]" if less_than is not None else None,
                },
                limit=limit,
                offset=offset,
                shop_id=shop_id,
            )

        super().__init__(handler=_list_stock, **kwargs)


class PrestaShopListCategories(_PrestaShopReadTool):
    name: str = "prestashop_list_categories"
    description: str | None = "List PrestaShop categories, by name or under a parent category."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_categories(
            name: str | None = Field(None, description="Text the name contains, in any language."),
            parent_id: int | None = Field(None, ge=1, description="Only the direct subcategories of this one."),
            active: bool | None = Field(None, description="True for visible categories, False for disabled ones."),
            limit: int = _limit(),
            offset: int = _offset(),
            language_id: int | None = _language_id(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            return await _list(
                self,
                "categories",
                filters={
                    "name": f"%[{_filter_text(name)}]%" if name is not None else None,
                    "id_parent": str(parent_id) if parent_id is not None else None,
                    "active": _filter_text(active) if active is not None else None,
                },
                fields=_CATEGORY_FIELDS,
                limit=limit,
                offset=offset,
                shop_id=shop_id,
                language_id=language_id,
            )

        super().__init__(handler=_list_categories, **kwargs)


class PrestaShopGetCategory(_PrestaShopReadTool):
    name: str = "prestashop_get_category"
    description: str | None = "Get a PrestaShop category with its texts, and the ids of its subcategories and products."

    def __init__(self, **kwargs: Any) -> None:
        async def _get_category(
            category_id: int = _identifier("category"),
            language_id: int | None = _language_id(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            return await _get(self, "categories", category_id, shop_id, language_id)

        super().__init__(handler=_get_category, **kwargs)


class PrestaShopListCustomers(_PrestaShopReadTool):
    name: str = "prestashop_list_customers"
    description: str | None = "Search PrestaShop customers by email, name or sign-up date, newest first."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_customers(
            email: str | None = Field(None, description="Exact email address."),
            firstname: str | None = Field(None, description="Text the first name contains."),
            lastname: str | None = Field(None, description="Text the last name contains."),
            created_from: str | None = Field(
                None, description="Signed up on or after this date (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS, shop time)."
            ),
            created_to: str | None = Field(None, description="Signed up on or before this date, that day included."),
            active: bool | None = Field(None, description="True for enabled accounts, False for disabled ones."),
            limit: int = _limit(),
            offset: int = _offset(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            return await _list(
                self,
                "customers",
                filters={
                    "email": _filter_text(email) if email is not None else None,
                    "firstname": f"%[{_filter_text(firstname)}]%" if firstname is not None else None,
                    "lastname": f"%[{_filter_text(lastname)}]%" if lastname is not None else None,
                    "date_add": _dates(created_from, created_to),
                    "active": _filter_text(active) if active is not None else None,
                },
                fields=_CUSTOMER_FIELDS,
                sort=("id_DESC",),
                limit=limit,
                offset=offset,
                shop_id=shop_id,
            )

        super().__init__(handler=_list_customers, **kwargs)


class PrestaShopGetCustomer(_PrestaShopReadTool):
    name: str = "prestashop_get_customer"
    description: str | None = (
        "Get a PrestaShop customer. Their postal addresses are in the 'addresses' resource, filtered by id_customer."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_customer(customer_id: int = _identifier("customer"), shop_id: int | None = _shop_id()) -> Any:
            return await _get(self, "customers", customer_id, shop_id)

        super().__init__(handler=_get_customer, **kwargs)


class PrestaShopListOrders(_PrestaShopReadTool):
    name: str = "prestashop_list_orders"
    description: str | None = (
        "Search PrestaShop orders by reference, customer, status or date, newest first. "
        "Statuses are in prestashop_list_order_states."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_orders(
            reference: str | None = Field(None, description="Exact order reference, e.g. 'XKBKNABJK'."),
            customer_id: int | None = Field(None, ge=1, description="Orders of this customer."),
            state_ids: list[int] | None = Field(None, description="Orders whose current status is one of these."),
            created_from: str | None = Field(
                None, description="Placed on or after this date (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS, shop time)."
            ),
            created_to: str | None = Field(None, description="Placed on or before this date, that day included."),
            limit: int = _limit(),
            offset: int = _offset(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            if state_ids is not None and not state_ids:
                raise ValueError("state_ids is empty. Leave it out to list orders in any status.")
            return await _list(
                self,
                "orders",
                filters={
                    "reference": _filter_text(reference) if reference is not None else None,
                    "id_customer": str(customer_id) if customer_id is not None else None,
                    "current_state": _any_of(state_ids) if state_ids is not None else None,
                    "date_add": _dates(created_from, created_to),
                },
                fields=_ORDER_FIELDS,
                sort=("id_DESC",),
                limit=limit,
                offset=offset,
                shop_id=shop_id,
            )

        super().__init__(handler=_list_orders, **kwargs)


class PrestaShopGetOrder(_PrestaShopReadTool):
    name: str = "prestashop_get_order"
    description: str | None = (
        "Get a PrestaShop order with its totals and products (associations.order_rows). "
        "current_state is an id from prestashop_list_order_states."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_order(order_id: int = _identifier("order"), shop_id: int | None = _shop_id()) -> Any:
            return await _get(self, "orders", order_id, shop_id)

        super().__init__(handler=_get_order, **kwargs)


class PrestaShopListOrderStates(_PrestaShopReadTool):
    name: str = "prestashop_list_order_states"
    description: str | None = (
        "List the order statuses of the PrestaShop shop with their ids, and whether each one marks the order as "
        "paid or shipped or has an email for the customer."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_order_states(
            limit: int = Field(100, ge=1, le=200, description="Records to return."),
            offset: int = _offset(),
            language_id: int | None = _language_id(),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            return await _list(
                self,
                "order_states",
                fields=_ORDER_STATE_FIELDS,
                limit=limit,
                offset=offset,
                shop_id=shop_id,
                language_id=language_id,
            )

        super().__init__(handler=_list_order_states, **kwargs)


# Tools below change the shop.


def _categories(default_category_id: int, category_ids: list[int]) -> dict[str, tuple[str, list[int]]]:
    ids = list(dict.fromkeys([default_category_id, *category_ids]))
    if any(category_id < 1 for category_id in ids):
        raise ValueError("Category ids are positive numbers.")
    return {"categories": ("category", ids)}


class PrestaShopCreateProduct(_PrestaShopTool):
    name: str = "prestashop_create_product"
    description: str | None = (
        "Create a simple product (no combinations) in PrestaShop. It is created disabled unless active is true, "
        "and with no units: set them with prestashop_update_stock."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_product(
            name: str | LocalizedText = Field(
                ...,
                description="Name. One text for every language, or texts by language id, the shop's default included.",
            ),
            price: float = Field(..., ge=0, description="Price without tax, in the shop's default currency."),
            default_category_id: int = Field(..., ge=1, description="Main category of the product."),
            category_ids: list[int] | None = Field(None, description="Other categories to show it in."),
            reference: str | None = Field(None, description="Reference (SKU)."),
            ean13: str | None = Field(None, description="EAN-13 barcode."),
            description: str | LocalizedText | None = _new_text("Full description, in HTML."),
            description_short: str | LocalizedText | None = _new_text("Summary, in HTML."),
            link_rewrite: str | LocalizedText | None = _new_text(
                "Last part of its URL. Made from the name if missing."
            ),
            manufacturer_id: int | None = Field(None, ge=1, description="Brand, from the 'manufacturers' resource."),
            tax_rules_group_id: int | None = Field(
                None, ge=1, description="Tax rule, from the 'tax_rule_groups' resource. No tax if missing."
            ),
            weight: float | None = Field(None, ge=0, description="Weight, in the shop's unit."),
            active: bool = Field(False, description="Put it on sale right away."),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            links = _categories(default_category_id, category_ids or [])
            values = _changes(
                name=name,
                price=price,
                id_category_default=default_category_id,
                reference=reference,
                ean13=ean13,
                description=description,
                description_short=description_short,
                link_rewrite=link_rewrite,
                id_manufacturer=manufacturer_id,
                id_tax_rules_group=tax_rules_group_id,
                weight=weight,
                active=active,
                # A creation blanks what it leaves out, defaults included: without these the product
                # cannot be seen in the back office, or not bought.
                state=1,
                available_for_order=True,
                show_price=True,
                minimal_quantity=1,
                visibility="both",
                condition="new",
                product_type="standard",
            )
            shop = _shop(self, shop_id)
            connection = await _connect(self)
            texts = ("name", "description", "description_short", "link_rewrite")
            values = await _in_every_language(connection, "products", values, texts, shop)
            return await _write(connection, "POST", "products", "products", _document("product", values, links), shop)

        super().__init__(handler=_create_product, **kwargs)


class PrestaShopUpdateProduct(_PrestaShopTool):
    name: str = "prestashop_update_product"
    description: str | None = (
        "Change fields of a PrestaShop product: texts, price, reference, status or categories. "
        "Only the fields given change. Its quantity is changed with prestashop_update_stock."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_product(
            product_id: int = _identifier("product"),
            name: LocalizedText | None = _text_changes("name"),
            price: float | None = Field(None, ge=0, description="Price without tax, in the shop's default currency."),
            active: bool | None = Field(None, description="True to put it on sale, False to take it off."),
            reference: str | None = Field(None, description="Reference (SKU)."),
            ean13: str | None = Field(None, description="EAN-13 barcode."),
            description: LocalizedText | None = _text_changes("full description, in HTML,"),
            description_short: LocalizedText | None = _text_changes("summary, in HTML,"),
            link_rewrite: LocalizedText | None = _text_changes("last part of its URL"),
            meta_title: LocalizedText | None = _text_changes("title for search engines"),
            meta_description: LocalizedText | None = _text_changes("description for search engines"),
            manufacturer_id: int | None = Field(None, ge=1, description="Brand, from the 'manufacturers' resource."),
            tax_rules_group_id: int | None = Field(
                None, ge=1, description="Tax rule, from the 'tax_rule_groups' resource."
            ),
            weight: float | None = Field(None, ge=0, description="Weight, in the shop's unit."),
            default_category_id: int | None = Field(None, ge=1, description="Main category. Needs category_ids."),
            category_ids: list[int] | None = Field(
                None,
                description="Every category to show it in: it leaves the others. Needs default_category_id.",
            ),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            if (default_category_id is None) != (category_ids is None):
                raise ValueError(
                    "Give default_category_id and category_ids together: the list replaces the current categories, "
                    "and the main one has to be in it."
                )
            links = _categories(default_category_id, category_ids or []) if default_category_id is not None else None
            values = _changes(
                name=name,
                price=price,
                active=active,
                reference=reference,
                ean13=ean13,
                description=description,
                description_short=description_short,
                link_rewrite=link_rewrite,
                meta_title=meta_title,
                meta_description=meta_description,
                id_manufacturer=manufacturer_id,
                id_tax_rules_group=tax_rules_group_id,
                weight=weight,
                id_category_default=default_category_id,
            )
            shop = _shop(self, shop_id)
            return await _update(await _connect(self), "products", "product", product_id, values, shop, links)

        super().__init__(handler=_update_product, **kwargs)


class PrestaShopDeleteProduct(_PrestaShopTool):
    name: str = "prestashop_delete_product"
    description: str | None = (
        "Permanently delete a PrestaShop product, with its combinations and images. It cannot be undone. "
        "To take a product off sale, use prestashop_update_product with active false."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _delete_product(product_id: int = _identifier("product"), shop_id: int | None = _shop_id()) -> Any:
            shop = _shop(self, shop_id)
            path = f"products/{product_id}"
            await _send(await _connect(self), "DELETE", path, path, params=_params(shop))
            return {"id": product_id, "deleted": True}

        super().__init__(handler=_delete_product, **kwargs)


class PrestaShopUpdateStock(_PrestaShopTool):
    name: str = "prestashop_update_stock"
    description: str | None = (
        "Set the available quantity of a PrestaShop product, or of one of its combinations. "
        "quantity is the new total, not units to add."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_stock(
            product_id: int = _identifier("product"),
            quantity: int = Field(..., ge=0, description="Units available from now on."),
            combination_id: int | None = Field(
                None, ge=1, description="Combination to set (id_product_attribute). Required if the product has any."
            ),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            shop = _shop(self, shop_id)
            connection = await _connect(self)
            params = _params(shop, display="full", **{"filter[id_product]": str(product_id)})
            what = f"the stock of product {product_id}"
            answer = await _send(connection, "GET", "stock_availables", what, params=params)
            rows = [_record(element) for element in _content(answer, what)]
            combinations = sorted({int(row.get("id_product_attribute") or 0) for row in rows} - {0})
            if combination_id is None and combinations:
                shown = ", ".join(map(str, combinations[:50]))
                raise ValueError(
                    f"Product {product_id} has combinations, and its total is the sum of theirs. "
                    f"Give combination_id, one of: {shown}{', ...' if len(combinations) > 50 else ''}."
                )
            matches = [row for row in rows if int(row.get("id_product_attribute") or 0) == (combination_id or 0)]
            if not matches:
                of = (
                    f"combination {combination_id} of product {product_id}"
                    if combination_id
                    else f"product {product_id}"
                )
                raise PrestaShopError(f"The shop keeps no stock for {of}.", status=404)
            if len(matches) > 1:
                raise ValueError(f"Several shops keep stock of product {product_id}. Give shop_id.")
            row = matches[0]
            updated = await _update(
                connection, "stock_availables", "stock_available", row["id"], {"quantity": quantity}, shop
            )
            return {
                "id_product": product_id,
                "id_product_attribute": combination_id or 0,
                "previous_quantity": int(row.get("quantity") or 0),
                "quantity": int(updated.get("quantity") or 0),
            }

        super().__init__(handler=_update_stock, **kwargs)


class PrestaShopCreateCategory(_PrestaShopTool):
    name: str = "prestashop_create_category"
    description: str | None = "Create a category in PrestaShop, under another one."

    def __init__(self, **kwargs: Any) -> None:
        async def _create_category(
            name: str | LocalizedText = Field(
                ...,
                description="Name. One text for every language, or texts by language id, the shop's default included.",
            ),
            parent_id: int = Field(
                ..., ge=1, description="Category it goes under. The top one is usually 2, 'Home'; 1 is a hidden root."
            ),
            description: str | LocalizedText | None = _new_text("Description, in HTML."),
            link_rewrite: str | LocalizedText | None = _new_text(
                "Last part of its URL. Made from the name if missing."
            ),
            active: bool = Field(True, description="Show it in the shop."),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            if link_rewrite is None:  # PrestaShop makes it itself, but not in every 1.7
                link_rewrite = {k: _slug(v) for k, v in name.items()} if isinstance(name, dict) else _slug(name)
                if not all(link_rewrite.values() if isinstance(link_rewrite, dict) else [link_rewrite]):
                    raise ValueError("No URL can be made from this name. Give link_rewrite, in a-z, 0-9 and hyphens.")
            values = _changes(
                name=name, link_rewrite=link_rewrite, description=description, active=active, id_parent=parent_id
            )
            shop = _shop(self, shop_id)
            connection = await _connect(self)
            texts = ("name", "description", "link_rewrite")
            values = await _in_every_language(connection, "categories", values, texts, shop)
            return await _write(connection, "POST", "categories", "categories", _document("category", values), shop)

        super().__init__(handler=_create_category, **kwargs)


class PrestaShopUpdateCategory(_PrestaShopTool):
    name: str = "prestashop_update_category"
    description: str | None = (
        "Change the texts, parent or visibility of a PrestaShop category. Only the fields given change."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_category(
            category_id: int = _identifier("category"),
            name: LocalizedText | None = _text_changes("name"),
            description: LocalizedText | None = _text_changes("description, in HTML,"),
            link_rewrite: LocalizedText | None = _text_changes("last part of its URL"),
            parent_id: int | None = Field(None, ge=1, description="Category to move it under."),
            active: bool | None = Field(None, description="True to show it in the shop, False to hide it."),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            if parent_id == category_id:
                raise ValueError("A category cannot be its own parent.")
            values = _changes(
                name=name, description=description, link_rewrite=link_rewrite, id_parent=parent_id, active=active
            )
            shop = _shop(self, shop_id)
            return await _update(await _connect(self), "categories", "category", category_id, values, shop)

        super().__init__(handler=_update_category, **kwargs)


class PrestaShopCreateCustomer(_PrestaShopTool):
    name: str = "prestashop_create_customer"
    description: str | None = (
        "Create a customer account in PrestaShop. It gets a random password that nobody sees: "
        "the customer sets their own with 'Forgot your password?'."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_customer(
            firstname: str = Field(..., min_length=1, description="First name."),
            lastname: str = Field(..., min_length=1, description="Last name."),
            email: str = Field(..., min_length=3, description="Email address, which is also the login."),
            group_id: int = Field(
                3,
                ge=1,
                description="Customer group, from the 'groups' resource. 3 is 'Customer' unless it was changed.",
            ),
            company: str | None = Field(None, description="Company name."),
            newsletter: bool = Field(False, description="Subscribe to the newsletter. Only if the person agreed."),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            shop = _shop(self, shop_id)
            connection = await _connect(self)
            await _check_email(connection, email, shop)
            values = _changes(
                firstname=firstname,
                lastname=lastname,
                email=email,
                passwd=secrets.token_urlsafe(24),
                id_default_group=group_id,
                company=company,
                newsletter=newsletter,
                active=True,
            )
            body = _document("customer", values, {"groups": ("group", [group_id])})
            return await _write(connection, "POST", "customers", "customers", body, shop)

        super().__init__(handler=_create_customer, **kwargs)


class PrestaShopUpdateCustomer(_PrestaShopTool):
    name: str = "prestashop_update_customer"
    description: str | None = (
        "Change the name, email, company, newsletter subscription or status of a PrestaShop customer. "
        "Only the fields given change."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_customer(
            customer_id: int = _identifier("customer"),
            firstname: str | None = Field(None, min_length=1, description="First name."),
            lastname: str | None = Field(None, min_length=1, description="Last name."),
            email: str | None = Field(None, min_length=3, description="Email address, which is also the login."),
            company: str | None = Field(None, description="Company name."),
            newsletter: bool | None = Field(None, description="Newsletter subscription. True only if they agreed."),
            active: bool | None = Field(None, description="False disables the account."),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            values = _changes(
                firstname=firstname,
                lastname=lastname,
                email=email,
                company=company,
                newsletter=newsletter,
                active=active,
            )
            shop = _shop(self, shop_id)
            connection = await _connect(self)
            if email is not None:
                await _check_email(connection, email, shop, customer_id)
            return await _update(connection, "customers", "customer", customer_id, values, shop)

        super().__init__(handler=_update_customer, **kwargs)


class PrestaShopUpdateOrderState(_PrestaShopTool):
    name: str = "prestashop_update_order_state"
    description: str | None = (
        "Move a PrestaShop order to another status, from prestashop_list_order_states. Depending on the status, "
        "PrestaShop also registers the payment, issues the invoice or moves stock. It does nothing if the order "
        "already has that status."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_order_state(
            order_id: int = _identifier("order"),
            state_id: int = _identifier("new status"),
            send_email: bool = Field(
                False, description="Send the customer the email of the new status, if it has one."
            ),
            shop_id: int | None = _shop_id(),
        ) -> Any:
            shop = _shop(self, shop_id)
            connection = await _connect(self)
            # PrestaShop checks neither, and would leave the order in a status that does not exist.
            order = await _fetch(connection, "orders", order_id, shop_id=shop)
            await _fetch(connection, "order_states", state_id, shop_id=shop)
            previous = int(order.get("current_state") or 0)
            result = {"id_order": order_id, "previous_state": previous, "current_state": state_id}
            if previous == state_id:
                return {**result, "changed": False}
            body = _document("order_history", {"id_order": order_id, "id_order_state": state_id})
            params = {"sendemail": "1"} if send_email else {}
            await _write(connection, "POST", "order_histories", f"the status of order {order_id}", body, shop, **params)
            return {**result, "changed": True}

        super().__init__(handler=_update_order_state, **kwargs)
