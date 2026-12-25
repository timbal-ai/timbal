"""Holded tools over its API v2 (``https://api.holded.com/api/v2``): contacts, sales and purchase documents, products
and stock, treasury, accounting, CRM, projects and the employee directory.

The key, first match wins:

- Tool field ``api_key``.
- ``Integration("holded")`` credential ``api_key``.
- Env ``HOLDED_API_KEY``, read only without an integration, so a server's settings never complete someone else's
  connection.

It goes in the ``Authorization`` header, to ``api.holded.com`` only: the address is fixed and redirects are not
followed. Each key has its own permissions, granted in Holded under Settings > Developers > Credentials, and they are
the real boundary. API v1 (``key`` header) is deprecated and these tools do not use it.

What the reference (https://www.holded.com/developers/api-reference, and the OpenAPI document it links) leads to:

- A document is created as a draft, unless the account approves new documents on saving. Creating reads the document
  back to say which one happened. Approving is a tool of its own. An issued invoice, receipt or credit note is never
  edited here: it is corrected with a credit note.
- ``PUT`` resets every field left out, for most documents and for products. Updates read the record, change what was
  asked and send all of it back. Holded does not return a few of those fields: the answer names them.
- Amounts come as text in the format of the account, so every request asks for a dot. They are rounded to the decimals
  returned, so what is going to be sent back is read with more of them.
- Two generations of the CRM and of Projects live in v2, and an account that has not been moved gets 403 from the
  current ones. Reading falls back to the previous ones. Writing does not.
- Nothing is idempotent. Only reads are retried.

Reading tools declare ``read_only``. The others change the account.
"""

import asyncio
import os
import re
from collections.abc import Awaitable, Callable
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple, get_args

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ..core.tool import Tool
from ..errors import CredentialNotAvailable
from ..platform.integrations import Integration
from ..types.file import File

if TYPE_CHECKING:
    import httpx

_API = "https://api.holded.com/api/v2"
_KEYS_PAGE = "Settings > Developers > Credentials"
_MAX_MESSAGE = 1_000

#: Attempts after the first one, for reads.
_RETRIES = 2
#: Longest wait asked by Holded that a read sits through, in seconds.
_MAX_WAIT = 20.0
#: Decimals asked for when an amount is going to be sent back. Holded rounds to the decimals it returns.
_EXACT_DECIMALS = 8

_ID = r"^[0-9a-f]{24}$"
_CURRENCY = r"^[A-Z]{3}$"
_EMAIL = re.compile(r"[^@\s,;]+@[^@\s,;]+")

DocumentType = Literal[
    "invoice",
    "sales_receipt",
    "credit_note",
    "receipt_note",
    "estimate",
    "proforma",
    "sales_order",
    "waybill",
    "purchase",
    "purchase_order",
    "purchase_receipt",
    "purchase_shipment",
    "purchase_refund",
]
ConvertibleType = Literal[
    "invoice",
    "sales_receipt",
    "credit_note",
    "estimate",
    "proforma",
    "sales_order",
    "waybill",
    "purchase",
    "purchase_order",
]


class _Document(NamedTuple):
    """What Holded lets do with one type of document."""

    path: str
    scope: str
    api_name: str
    """Its name in conversions and numbering series."""
    actions: frozenset[str] = frozenset()
    takes: frozenset[str] = frozenset()
    """Fields of a new one, besides those every type takes."""
    updates: frozenset[str] = frozenset()
    """Fields of an update."""
    unreadable: tuple[str, ...] = ()
    """Fields an update resets and a read does not return."""
    filters: frozenset[str] = frozenset()
    fiscal: bool = False
    """Approving it issues it, and from then on it cannot be edited or deleted."""
    partial: bool = False
    """An update changes only what is sent."""
    one: str | None = None
    """Path of a single one, when it is not under the path of the list."""

    @property
    def single(self) -> str:
        return self.one or self.path


_ISSUED = frozenset({"approve", "send", "pdf", "pay", "delete"})
_SALE = frozenset({"body", "number_line_id", "warehouse_id", "sales_channel_id", "payment_method_id"})
_DATED = frozenset({"date", "due_date", "items"})
_DESIGNED = _DATED | {"design_id"}
_DETAILS = frozenset(
    {
        "contact_id",
        "contact_name",
        "description",
        "notes",
        "language",
        "currency",
        "currency_change",
        "tags",
        "custom_fields",
        "discount",
        "payment_method_id",
    }
)

_DOCUMENTS: dict[str, _Document] = {
    "invoice": _Document(
        "invoices",
        "sales:invoices",
        "invoice",
        actions=_ISSUED | {"cancel"},
        takes=_SALE,
        updates=_DESIGNED | _DETAILS | {"body", "number_line_id", "warehouse_id", "sales_channel_id"},
        unreadable=("design_id", "number_line_id", "sales_channel_id"),
        filters=frozenset({"approval_status", "due_date", "outstanding", "sort_due_date", "sort"}),
        fiscal=True,
    ),
    "sales_receipt": _Document(
        "sales-receipts",
        "sales:receipts",
        "salesreceipt",
        actions=_ISSUED,
        takes=_SALE,
        updates=_DESIGNED,
        unreadable=("design_id",),
        filters=frozenset({"approval_status", "outstanding", "sort_due_date", "sort"}),
        fiscal=True,
    ),
    "credit_note": _Document(
        "credit-notes",
        "sales:invoices",
        "creditnote",
        actions=_ISSUED,
        takes=_SALE,
        updates=_DESIGNED,
        unreadable=("design_id",),
        filters=frozenset({"approval_status", "outstanding", "sort_due_date", "sort"}),
        fiscal=True,
    ),
    "receipt_note": _Document(
        "receipt-notes",
        "sales:invoices",
        "receiptnote",
        actions=_ISSUED,
        takes=_SALE,
        updates=_DESIGNED,
        unreadable=("design_id",),
        filters=frozenset({"approval_status", "outstanding", "sort_due_date", "sort"}),
        fiscal=True,
    ),
    "estimate": _Document(
        "estimates",
        "sales:estimates",
        "estimate",
        actions=frozenset({"approve", "send", "pdf", "delete"}),
        takes=_SALE - {"warehouse_id"},
        updates=_DESIGNED | {"body", "tax_included"},
        unreadable=("design_id", "body", "tax_included", "show_total", "show_discount"),
        filters=frozenset({"approval_status", "sort_due_date", "sort"}),
    ),
    "proforma": _Document(
        "proformas",
        "sales:proforms",
        "proform",
        actions=frozenset({"approve", "send", "pdf", "delete"}),
        takes=_SALE - {"body", "payment_method_id"},
        updates=_DESIGNED,
        unreadable=("design_id",),
        filters=frozenset({"sort_due_date", "sort"}),
    ),
    "sales_order": _Document(
        "sales-orders",
        "inventory:sales-orders",
        "salesorder",
        actions=frozenset({"approve", "send", "pdf", "delete", "cancel"}),
        takes=_SALE - {"body", "payment_method_id"},
        updates=_DESIGNED,
        unreadable=("design_id",),
        filters=frozenset({"approval_status", "sort_due_date", "sort"}),
    ),
    "waybill": _Document(
        "waybills",
        "inventory:shipments",
        "waybill",
        actions=frozenset({"approve", "send", "pdf", "delete"}),
        takes=_SALE - {"body", "payment_method_id"},
        updates=_DESIGNED,
        unreadable=("design_id",),
        filters=frozenset({"sort_due_date", "sort"}),
    ),
    "purchase": _Document(
        "purchases",
        "accounting:purchases",
        "purchase",
        actions=frozenset({"approve", "pay", "delete"}),
        takes=frozenset({"number", "number_line_id", "warehouse_id", "payment_method_id"}),
        updates=_DATED | {"number", "number_line_id", "deduction_date"},
        filters=frozenset({"approval_status", "due_date", "outstanding", "sort_due_date", "sort"}),
    ),
    "purchase_order": _Document(
        "purchase-orders",
        "inventory:purchase-orders",
        "order",
        actions=frozenset({"approve", "send", "pdf", "delete"}),
        takes=frozenset({"number", "warehouse_id"}),
        updates=_DATED | {"number"},
        filters=frozenset({"sort_due_date", "sort"}),
    ),
    "purchase_receipt": _Document(
        "purchase-receipts",
        "accounting:purchases",
        "purchasereceipt",
        actions=frozenset({"delete"}),
        takes=frozenset({"number", "payment_method_id"}),
        updates=_DATED | _DETAILS | {"number"},
        filters=frozenset({"approval_status", "outstanding", "sort"}),
        partial=True,
    ),
    "purchase_shipment": _Document(
        "purchase-shipments",
        "inventory:purchase-shipments",
        "purchaseshipment",
        actions=frozenset({"approve", "delete"}),
        takes=frozenset({"number", "warehouse_id"}),
        updates=_DATED | {"number"},
        filters=frozenset({"outstanding", "sort_due_date", "sort"}),
        partial=True,
    ),
    "purchase_refund": _Document(
        "purchase-refunds",
        "accounting:purchases",
        "purchaserefund",
        takes=frozenset({"number_line_id", "payment_method_id"}),
        filters=frozenset({"approval_status", "outstanding"}),
        one="purchases/refund",
    ),
}

#: Document types that have no contact of their own when none is given.
_CONTACT_OPTIONAL = frozenset({"sales_receipt", "receipt_note"})

#: Fields of a line every type takes. Only an invoice takes the others.
_LINE_FIELDS = frozenset(
    {
        "name",
        "description",
        "product_id",
        "variant_id",
        "units",
        "price",
        "discount",
        "taxes",
        "sku",
        "account",
        "project_id",
        "unit_type",
        "supplied",
    }
)
_INVOICE_LINE_FIELDS = _LINE_FIELDS | {"service_id", "cost_price", "retention", "tags", "weight"}
_LINE_NUMBERS = frozenset({"units", "discount", "cost_price", "retention", "weight"})

#: The arguments of these tools, by the name Holded gives them.
_ARGUMENTS = {
    "items": "lines",
    "number": "supplier_number",
    "number_line_id": "numbering_series_id",
    "discount": "discount_percent",
    "currency_change": "exchange_rate",
}

#: What an update may lose, in words.
_LOST = {
    "design_id": "design_id (the template it is printed with)",
    "number_line_id": "numbering_series_id",
    "sales_channel_id": "sales_channel_id",
    "body": "body (the text printed on it)",
    "tax_included": "tax_included (whether prices include taxes)",
    "show_total": "whether the PDF shows the total",
    "show_discount": "whether the PDF shows discounts",
}

_DOCUMENT_SUMMARY = (
    "id",
    "document_number",
    "contact_id",
    "contact_name",
    "description",
    "date",
    "due_date",
    "subtotal",
    "tax",
    "total",
    "currency",
    "status",
    "tags",
    "payments_total",
    "payments_pending",
)
_DOCUMENT_STATE = (
    "id",
    "document_number",
    "draft",
    "approved_at",
    "contact_name",
    "date",
    "due_date",
    "subtotal",
    "tax",
    "total",
    "currency",
    "status",
)
_CONTACT_SUMMARY = (
    "id",
    "name",
    "trade_name",
    "type",
    "code",
    "vat_number",
    "custom_id",
    "is_person",
    "email",
    "phone",
    "mobile",
    "tags",
)
_PRODUCT_SUMMARY = (
    "id",
    "kind",
    "name",
    "sku",
    "barcode",
    "price",
    "taxes",
    "total",
    "cost",
    "has_stock",
    "stock",
    "for_sale",
    "for_purchase",
    "archived",
)
#: What the API takes back of a product. Stock has its own endpoint.
_PRODUCT_FIELDS = (
    "name",
    "description",
    "sku",
    "barcode",
    "price",
    "cost",
    "purchase_price",
    "weight",
    "tags",
    "taxes",
    "for_sale",
    "for_purchase",
    "archived",
    "warehouse_id",
    "sales_channel_id",
    "exp_account_id",
)
_DEAL_FIELDS = (
    "id",
    "name",
    "funnel_id",
    "stage_id",
    "status",
    "amount",
    "currency",
    "expected_close_date",
    "owner",
    "person",
    "company",
    "tags",
    "hot",
    "probability",
    "is_rotting",
    "created_at",
    "closed_at",
)
_LEAD_FIELDS = (
    "id",
    "name",
    "funnel_id",
    "stage_id",
    "status",
    "value",
    "potential",
    "due_date",
    "contact_id",
    "contact_name",
    "person_id",
    "person_name",
    "assigned_to",
    "created_at",
)
_PROJECT_FIELDS = (
    "id",
    "name",
    "code",
    "client",
    "status",
    "start_date",
    "end_date",
    "tags",
    "members",
    "summary",
    "archived_at",
)
_PREVIOUS_PROJECT_FIELDS = (
    "id",
    "name",
    "key",
    "contact_id",
    "contact_name",
    "status",
    "start_date",
    "due_date",
    "tags",
    "number_of_tasks",
    "completed_tasks",
    "billable",
    "archived",
)
_TASK_FIELDS = (
    "id",
    "project_id",
    "number",
    "name",
    "status",
    "type",
    "priority",
    "assignee_ids",
    "tags",
    "start_date",
    "due_date",
    "parent_id",
    "estimated_hours",
    "subtask_counts",
    "comment_count",
)
_PREVIOUS_TASK_FIELDS = (
    "id",
    "project_id",
    "name",
    "status",
    "status_name",
    "priority",
    "assigned_to",
    "start_date",
    "due_date",
    "archived",
)
#: The directory. The API also returns salaries, bank accounts and identity numbers, which never leave this module.
_EMPLOYEE_FIELDS = (
    "id",
    "holded_user_id",
    "full_name",
    "email",
    "company_phone",
    "code",
    "job_title",
    "team_ids",
    "reporting_to",
)


class HoldedError(ValueError):
    """Holded refused a request, or did not answer as its API does."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class HoldedLine(BaseModel):
    """A line of a document."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="What is sold or bought, as printed.")
    kind: Literal["item", "title"] = Field(
        "item", description="'title' is a heading between lines: only its name counts, and it has no amount."
    )
    units: float = Field(1, allow_inf_nan=False, description="Quantity.")
    price: float | None = Field(
        None, allow_inf_nan=False, description="Unit price before taxes. Required, also for a catalog product."
    )
    discount_percent: float | None = Field(None, ge=0, le=100, description="Discount on this line, as a percentage.")
    taxes: list[str] | None = Field(
        None,
        description="Tax keys from holded_list_taxes, e.g. ['s_iva_21'] when selling or ['p_iva_21'] when buying. "
        "Left out, the default taxes of the contact apply, or else those of the account. An empty list is no tax.",
    )
    retention_percent: float | None = Field(
        None, ge=0, le=100, description="IRPF withholding, as a percentage. Invoices only: elsewhere use its tax key."
    )
    description: str | None = Field(None, description="Longer text under the name.")
    product_id: str | None = Field(None, pattern=_ID, description="Catalog product, to move its stock.")
    variant_id: str | None = Field(None, pattern=_ID, description="Variant of product_id.")
    service_id: str | None = Field(None, pattern=_ID, description="Catalog service.")
    sku: str | None = Field(None, description="Reference printed on the line.")
    account: str | None = Field(
        None, description="Accounting account: id of a sales or expenses account from holded_list_settings."
    )
    project_id: str | None = Field(None, pattern=_ID, description="Project the line belongs to.")
    unit_type: str | None = Field(None, description="Unit of measure, e.g. 'kg'.")
    supplied: bool | None = Field(
        None, description="True for a suplido: an expense paid on behalf of the client, outside the tax base."
    )


class HoldedLedgerLine(BaseModel):
    """A line of a ledger entry: an amount on one of its two sides."""

    model_config = ConfigDict(extra="forbid")

    account: int = Field(ge=1, description="Full account number from holded_list_accounts, e.g. 43000001.")
    debit: float = Field(0, ge=0, allow_inf_nan=False, description="Amount in the debit side, two decimals at most.")
    credit: float = Field(0, ge=0, allow_inf_nan=False, description="Amount in the credit side, two decimals at most.")
    description: str | None = Field(None, description="Text of this line.")
    tags: list[str] | None = None


class HoldedAddress(BaseModel):
    """The billing address of a contact."""

    model_config = ConfigDict(extra="forbid")

    address: str | None = Field(None, description="Street and number.")
    city: str | None = None
    postal_code: str | None = None
    province: str | None = None
    country: str | None = Field(None, description="Name of the country.")
    country_code: str | None = Field(None, pattern=r"^[A-Z]{2}$", description="ISO 3166-1 alpha-2, e.g. 'ES'.")


class HoldedCustomField(BaseModel):
    """The value of a custom field."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(min_length=1, description="Id of the field.")
    value: str | float | list[str] | None = Field(description="Its value. None clears it.")


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


def _secret(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    return (str(value).strip() or None) if value is not None else None


async def _key(tool: Any) -> str:
    key = _secret(tool.api_key)
    if key is None and isinstance(tool.integration, Integration):
        key = _secret((await tool.integration.resolve()).get("api_key"))
        if key is None:
            # Not CredentialNotAvailable: the platform would run the tool with another account's connection.
            raise ValueError("The Holded integration of this tool holds no api_key. Connect it again.")
    elif key is None:
        key = _secret(os.getenv("HOLDED_API_KEY"))
    if key is None:
        raise CredentialNotAvailable("Holded", missing=["api_key"], env_vars=["HOLDED_API_KEY"])
    if not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError(f"The Holded api_key has characters no key has. Copy it again from {_KEYS_PAGE}.")
    return key


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


def _seconds(response: "httpx.Response") -> float | None:
    """The wait Holded asks for. Not a date: the documentation gives seconds."""
    value = response.headers.get("retry-after", "").strip()
    return float(value) if value.isdigit() else None


def _wait(response: "httpx.Response", attempt: int) -> float | None:
    """How long to wait before reading again, or None when trying again is not worth it."""
    if response.status_code == 429:
        asked = _seconds(response)
        # Out of the monthly quota, the wait is until the next period.
        if asked is not None:
            return asked if asked <= _MAX_WAIT else None
        return None if response.headers.get("x-api-usage-remaining") == "0" else 2.0**attempt
    return 2.0**attempt if response.status_code in (502, 503, 504) else None


def _reported(response: "httpx.Response") -> str:
    """What Holded says went wrong, with the fields at fault."""
    try:
        problem = response.json()
    except ValueError:
        return ""
    if not isinstance(problem, dict):
        return ""
    text = str(problem.get("detail") or problem.get("message") or problem.get("title") or "").strip()
    errors = problem.get("errors")
    if isinstance(errors, dict):
        for field, found in errors.items():
            reasons = [item.get("message") if isinstance(item, dict) else item for item in _as_list(found)]
            text += f"; {field}: {', '.join(str(reason) for reason in reasons if reason)}"
    return text.strip("; ").rstrip(".")


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _limit_reached(response: "httpx.Response") -> str:
    wait = _seconds(response)
    if response.headers.get("x-ratelimit-window") == "month" or response.headers.get("x-api-usage-remaining") == "0":
        when = f" It renews in {wait / 86_400:.1f} days." if wait else ""
        return f"The account has used up the API calls its Holded plan includes this month.{when}"
    return (
        f"Holded's limit of calls per minute was reached. Try again in {f'{wait:.0f}' if wait else 'about 60'} seconds."
    )


def _raise(response: "httpx.Response", what: str, scope: str, key: str) -> None:
    """Raise what went wrong, in words that say how to fix it. `what` names the record or list asked for."""
    status = response.status_code
    detail = _reported(response)
    said = f" Holded says: {detail}." if detail else ""
    if 300 <= status < 400:
        message = f"Holded redirected the request for {what}, and the key is not sent along."
    elif status == 401:
        message = f"Holded refused the key. Check api_key, or create one in {_KEYS_PAGE}.{said}"
    elif status == 402:
        message = f"The plan of the Holded account does not allow this, or it has reached its limit.{said}"
    elif status == 403:
        message = f"The key may not do this. It needs the permission {scope}, granted in {_KEYS_PAGE}.{said}"
        if "crm" in scope:
            message += " It also happens when the account is still on the previous CRM."
        elif "projects" in scope:
            message += " It also happens when the account is still on the previous Projects."
    elif status == 404:
        message = f"Holded has not found {what}.{said}"
    elif status == 429:
        message = _limit_reached(response)
    else:
        verb = "failed on" if status >= 500 else "refused"
        message = f"Holded {verb} the request for {what} (HTTP {status}): {detail or 'no reason given'}."
        if status >= 500 and response.request.method != "GET":
            message += " The change may have been made: read it before trying again."
    message = message.replace(key, "[key]")
    if len(message) > _MAX_MESSAGE:
        message = f"{message[:_MAX_MESSAGE]}..."
    raise HoldedError(message, status=status)


async def _send(
    key: str,
    method: str,
    path: str,
    what: str,
    scope: str,
    *,
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
    exact: bool = False,
    accept: str = "application/json",
) -> "httpx.Response":
    import httpx

    headers = {"Authorization": f"Bearer {key}", "Accept": accept, "X-Number-Format": "dot"}
    if exact:
        headers["X-Decimals"] = str(_EXACT_DECIMALS)
    query = {name: value for name, value in (params or {}).items() if value is not None}
    retries = _RETRIES if method == "GET" else 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
        for attempt in range(retries + 1):
            try:
                response = await client.request(method, f"{_API}/{path}", params=query, json=body, headers=headers)
            except httpx.RequestError as exc:
                if attempt < retries and not isinstance(exc, httpx.TimeoutException):
                    await asyncio.sleep(2.0**attempt)
                    continue
                reason = f"{type(exc).__name__}: {exc}".rstrip(": ").replace(key, "[key]")
                message = f"Could not reach Holded ({reason})."
                never_left = isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout)
                if method != "GET" and not never_left:
                    message = (
                        f"The connection to Holded failed before it answered ({reason}). The change to {what} may "
                        "have been made: read it before trying again."
                    )
                raise HoldedError(message) from None
            wait = _wait(response, attempt) if attempt < retries else None
            if wait is None:
                break
            await asyncio.sleep(wait)
    if not response.is_success:
        _raise(response, what, scope, key)
    return response


def _content(response: "httpx.Response", what: str) -> dict[str, Any]:
    """The JSON object of an answer. Several writes answer with nothing."""
    if not response.content.strip() and response.request.method != "GET":
        return {}
    try:
        content = response.json()
    except ValueError:
        content = None
    if not isinstance(content, dict):
        message = f"What answered the request for {what} is not Holded's API."
        if response.request.method != "GET":
            message += " The change may have been made: read it before trying again."
        raise HoldedError(message, status=response.status_code)
    return content


async def _get(
    key: str, path: str, what: str, scope: str, params: dict[str, Any] | None = None, *, exact: bool = False
) -> dict[str, Any]:
    return _content(await _send(key, "GET", path, what, scope, params=params, exact=exact), what)


async def _write(
    key: str, method: str, path: str, what: str, scope: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    return _content(await _send(key, method, path, what, scope, body=body), what)


async def _create(key: str, path: str, what: str, scope: str, body: dict[str, Any]) -> str:
    """Create a record and return its id."""
    created = (await _write(key, "POST", path, what, scope, body)).get("id")
    if not isinstance(created, str) or not re.fullmatch(_ID, created):
        raise HoldedError(f"Holded did not say the id of {what}. It may have been created: look before trying again.")
    return created


def _pick(record: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    return {name: record[name] for name in fields if name in record}


def _records(content: dict[str, Any], what: str) -> list[dict[str, Any]]:
    items = content.get("items")
    if not isinstance(items, list):
        raise HoldedError(f"What answered the request for {what} is not Holded's API.")
    return [item for item in items if isinstance(item, dict)]


async def _page(
    key: str, path: str, what: str, scope: str, fields: tuple[str, ...], params: dict[str, Any]
) -> dict[str, Any]:
    """One page of a list, and the cursor of the next one."""
    content = await _get(key, path, what, scope, params)
    items = [_pick(record, fields) for record in _records(content, what)]
    has_more = bool(content.get("has_more"))
    return {
        "items": items,
        "count": len(items),
        "has_more": has_more,
        "next_cursor": content.get("cursor") if has_more else None,
    }


def _first(items: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    """The start of a list Holded returns whole."""
    return {"items": items[:limit], "count": min(len(items), limit), "total": len(items)}


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def _day(name: str, value: str) -> str:
    """A calendar day. Holded's dates have no time, and it reads one with an offset in its own time zone."""
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError:
        raise ValueError(f"{name} is {value!r}, which is not a day. Use YYYY-MM-DD.") from None


def _days(**values: str | None) -> dict[str, str | None]:
    """The two ends of a range, in order."""
    days = {name: _day(name, value) if value is not None else None for name, value in values.items()}
    (first, start), (last, end) = days.items()
    if start and end and start > end:
        raise ValueError(f"The dates are the wrong way round: {first} is {start} and {last} is {end}.")
    return days


def _plain(value: float | Decimal) -> str:
    """A number as text with a dot, without an exponent or trailing zeros."""
    return format(Decimal(str(value)).normalize(), "f")


def _money(name: str, value: float) -> str:
    text = format(Decimal(str(value)), "f")
    if len(text.partition(".")[2].rstrip("0")) > 2:
        raise ValueError(f"{name} is {text}, and an amount has two decimals at most.")
    return format(Decimal(text), ".2f")


def _decimal(value: Any) -> Decimal | None:
    """A number Holded returned, or None when it is not one."""
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _given(**values: Any) -> dict[str, Any]:
    return {name: value for name, value in values.items() if value is not None}


def _emails(name: str, values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    if not values:
        raise ValueError(f"{name} is empty. Leave it out instead.")
    for value in values:
        if not _EMAIL.fullmatch(value):
            raise ValueError(f"{name} has {value!r}, which is not an email address.")
    return values


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


def _document(tool: Any, document_type: str, action: str | None = None) -> _Document:
    """What can be done with a type of document, once this tool may work on it and it admits the action."""
    if tool.document_types is not None and document_type not in tool.document_types:
        raise ValueError(f"This tool only works on {', '.join(tool.document_types)}, not on {document_type}.")
    document = _DOCUMENTS[document_type]
    if action is not None and action not in document.actions:
        able = [name for name, other in _DOCUMENTS.items() if action in other.actions]
        verbs = {"pdf": "download as PDF", "pay": "record payments on", "send": "email"}
        raise ValueError(f"Holded does not {verbs.get(action, action)} a {document_type}. It does: {', '.join(able)}.")
    return document


def _line(line: HoldedLine, accepted: frozenset[str]) -> dict[str, Any]:
    if line.kind == "title":
        return {"name": line.name, "type": "title"}
    if line.price is None:
        raise ValueError(f"The line {line.name!r} has no price. Holded does not take it from the catalog.")
    if line.variant_id and not line.product_id:
        raise ValueError(f"The line {line.name!r} has a variant_id without its product_id.")
    if line.taxes is None and (line.product_id or line.service_id):
        raise ValueError(
            f"The line {line.name!r} is a catalog product or service, and Holded does not take its taxes from there. "
            "Give its taxes, or an empty list for none."
        )
    values = _given(
        name=line.name,
        description=line.description,
        product_id=line.product_id,
        variant_id=line.variant_id,
        service_id=line.service_id,
        units=line.units,
        price=_plain(line.price),
        discount=line.discount_percent,
        taxes=line.taxes,
        retention=line.retention_percent,
        sku=line.sku,
        account=line.account,
        project_id=line.project_id,
        unit_type=line.unit_type,
        supplied=line.supplied,
    )
    if refused := set(values) - accepted:
        names = {"retention": "retention_percent"}
        raise ValueError(
            f"The line {line.name!r} has {', '.join(sorted(names.get(name, name) for name in refused))}, which Holded "
            "does not take here. A withholding outside an invoice is one more key in taxes."
        )
    return values


def _lines(lines: list[HoldedLine], accepted: frozenset[str]) -> list[dict[str, Any]]:
    if all(line.kind == "title" for line in lines):
        raise ValueError("A document needs at least one line that is not a title.")
    return [_line(line, accepted) for line in lines]


def _default_taxes(lines: list[HoldedLine]) -> bool:
    """Whether to ask for the account's taxes where a line has none, instead of leaving it untaxed."""
    items = [line for line in lines if line.kind == "item"]
    unsaid = [line.name for line in items if line.taxes is None]
    # The request is for the whole document, and Holded does not say it tells an empty list from none.
    if unsaid and any(line.taxes == [] for line in items):
        raise ValueError(f"Some lines say they have no tax and {unsaid[0]!r} says nothing. Give taxes on every line.")
    return bool(unsaid)


def _refuse_foreign(document_type: str, fields: dict[str, Any], accepted: frozenset[str], verb: str) -> None:
    refused = sorted(_ARGUMENTS.get(name, name) for name in set(fields) - accepted)
    if refused:
        raise ValueError(f"Holded does not {verb} {', '.join(refused)} on a {document_type}.")


def _is_approved(stored: dict[str, Any]) -> bool:
    return bool(stored.get("approved_at")) or stored.get("draft") is False


def _is_issued(stored: dict[str, Any]) -> bool:
    """Whether to treat a document as issued. When Holded does not say it is a draft, having a number is enough."""
    return _is_approved(stored) or (stored.get("draft") is None and bool(stored.get("document_number")))


def _state(stored: dict[str, Any]) -> dict[str, Any]:
    return _pick(stored, _DOCUMENT_STATE)


async def _read_document(
    key: str, document_type: str, document: _Document, document_id: str, *, exact: bool = False
) -> dict[str, Any]:
    path = f"{document.single}/{document_id}"
    return await _get(key, path, f"the {document_type} {document_id}", f"{document.scope}.read", exact=exact)


async def _state_after(
    key: str, document_type: str, document: _Document, document_id: str, *, done: str
) -> dict[str, Any]:
    """How a document was left. The change is made: failing to read it is not failing to make it."""
    try:
        return _state(await _read_document(key, document_type, document, document_id))
    except HoldedError as exc:
        return {"id": document_id, "note": f"It was {done}, but it could not be read afterwards. {exc}"}


async def _new_document(key: str, document_type: str, document_id: str) -> dict[str, Any]:
    """The state of a document just created, saying so when the account issued it on the spot."""
    document = _DOCUMENTS[document_type]
    state = await _state_after(key, document_type, document, document_id, done="created")
    if document.fiscal and "note" not in state and _is_issued(state):
        state["note"] = (
            "It is not a draft: this Holded account approves new documents on saving, so it is already issued."
        )
    return {"document_type": document_type, **state}


def _stored_lines(what: str, stored: dict[str, Any], accepted: frozenset[str]) -> list[dict[str, Any]]:
    """The lines of a document as an update takes them."""
    lines = []
    for found in stored.get("lines") or []:
        line: dict[str, Any] = {}
        for name in _INVOICE_LINE_FIELDS:
            value = found.get(name)
            if name == "price" or name in _LINE_NUMBERS:
                number = _decimal(value)
                if number is None:
                    continue
                value = _plain(number) if name == "price" else float(number)
            if value is None:
                continue
            if name in accepted:
                line[name] = value
            elif name == "retention" and value:
                raise ValueError(
                    f"An update would lose the {value:g}% withheld on the line {found.get('name')!r} of {what}. Give all "
                    "its lines, with the withholding as one more key in taxes."
                )
        lines.append(line)
    return lines


def _stored_fields(stored: dict[str, Any], updates: frozenset[str]) -> dict[str, Any]:
    """The fields of a document that an update would reset, except its lines and its discount."""
    names = updates - {"items", "discount", "number", "currency_change"}
    values = {name: stored[name] for name in names if stored.get(name) is not None}
    if "number" in updates and stored.get("document_number"):
        values["number"] = stored["document_number"]
    rate = _decimal(stored.get("currency_change"))
    if "currency_change" in updates and rate not in (None, 1):  # 1 is also how Holded says there is none
        values["currency_change"] = float(rate)
    return values


#: What an update could move without being asked, among what Holded returns.
_WATCHED = (
    "document_number",
    "contact_id",
    "contact_name",
    "description",
    "date",
    "due_date",
    "deduction_date",
    "notes",
    "body",
    "language",
    "currency",
    "tags",
    "custom_fields",
    "warehouse_id",
    "payment_method_id",
    "shipping_address",
)
_WATCHED_IN_LINES = ("name", "description", "product_id", "variant_id", "service_id", "taxes", "account", "project_id")


def _also_changed(before: dict[str, Any], after: dict[str, Any], changes: dict[str, Any]) -> list[str]:
    """What is not as it was, besides what was asked. Holded resets what an update leaves out."""
    asked = set(changes) | ({"document_number"} if "number" in changes else set())
    if "contact_id" in asked:
        asked |= {"contact_name", "language", "payment_method_id", "shipping_address"}
    moved = [name for name in _WATCHED if name not in asked and (before.get(name) or None) != (after.get(name) or None)]
    if not asked & {"date", "due_date"}:
        old, new = ([due.get("date") for due in side.get("multiple_due_dates") or []] for side in (before, after))
        if old != new:
            moved.append("multiple_due_dates")
    if "items" in asked:
        return moved
    old, new = ([_pick(line, _WATCHED_IN_LINES) for line in side.get("lines") or []] for side in (before, after))
    if old != new:
        moved.append("lines")
    was, now = _decimal(before.get("total")), _decimal(after.get("total"))
    if was is not None and now is not None and not asked & {"discount", "tax_included", "contact_id"}:
        last_decimal = Decimal(1).scaleb(min(int(now.as_tuple().exponent), 0))
        if abs(was - now) >= last_decimal:
            moved.append("total")
    return moved


async def _update_document(
    key: str, document_type: str, document: _Document, document_id: str, changes: dict[str, Any]
) -> dict[str, Any]:
    what = f"the {document_type} {document_id}"
    path = f"{document.single}/{document_id}"
    if document.partial:
        await _write(key, "PUT", path, what, f"{document.scope}.write", changes)
        return await _state_after(key, document_type, document, document_id, done="updated")

    stored = await _read_document(key, document_type, document, document_id, exact=True)
    if document.fiscal and _is_issued(stored):
        raise ValueError(
            f"{stored.get('document_number') or what} is issued and is not edited. Correct it with a credit note: "
            "holded_convert_document makes one from an invoice."
        )
    body = _stored_fields(stored, document.updates)
    if "contact_id" in changes:
        body.pop("contact_name", None)
    if "items" not in changes:
        accepted = _INVOICE_LINE_FIELDS if document_type == "invoice" else _LINE_FIELDS
        body["items"] = _stored_lines(what, stored, accepted)
    discount = _decimal(stored.get("discount"))
    if "discount" in document.updates and "discount" not in changes and discount:
        raise ValueError(
            f"An update would remove the discount of {_plain(discount)} on the total of {what}. Holded returns it as an "
            "amount and takes it as a percentage: give discount_percent, 0 to remove it."
        )
    not_kept = [_LOST[name] for name in document.unreadable if name not in changes and name not in body]
    if "items" not in changes and any(not _decimal(line.get("price")) for line in stored.get("lines") or []):
        not_kept.append("which lines are titles")
    await _write(key, "PUT", path, what, f"{document.scope}.write", body | changes)

    try:
        after = await _read_document(key, document_type, document, document_id)
    except HoldedError as exc:
        return {"id": document_id, "note": f"It was updated, but it could not be read afterwards. {exc}"}
    return {**_state(after), "also_changed": _also_changed(stored, after, changes), "may_be_reset": not_kept}


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def _limit(most: int = 100) -> Any:
    return Field(20, ge=1, le=most, description="Records to return.")


def _cursor() -> Any:
    return Field(None, description="next_cursor of the previous page. Keep the same filters.")


def _identifier(what: str) -> Any:
    return Field(..., pattern=_ID, description=f"Id of the {what} (24 hexadecimal characters).")


def _optional_id(description: str) -> Any:
    return Field(None, pattern=_ID, description=description)


def _setting(kind: str) -> str:
    return f"from holded_list_settings (kind '{kind}')"


_DOCUMENT_TYPE_HELP = (
    "invoice (factura), sales_receipt (ticket), credit_note (factura rectificativa), receipt_note (rectificativa de "
    "ticket), estimate (presupuesto), proforma, sales_order (pedido), waybill (albarán), purchase (factura de "
    "compra), purchase_order (pedido de compra), purchase_receipt (ticket de compra), purchase_shipment (albarán de "
    "compra) or purchase_refund (rectificativa de compra)."
)


def _type_of_document() -> Any:
    return Field(..., description=_DOCUMENT_TYPE_HELP)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


class _HoldedTool(Tool):
    """Connection fields shared by every Holded tool."""

    integration: Annotated[str, Integration("holded")] | None = None
    api_key: SecretStr | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {
            **super().get_config(),
            **self._annotate_config({"integration": self.integration, "api_key": self.api_key}),
        }


class _HoldedReadTool(_HoldedTool):
    """A tool that only sends GET requests."""

    read_only: bool = True


class _HoldedDocumentTool(_HoldedTool):
    """A tool that works on every type of document, or only on those in ``document_types``."""

    document_types: list[DocumentType] | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {**super().get_config(), **self._annotate_config({"document_types": self.document_types})}


class _HoldedDocumentReadTool(_HoldedDocumentTool):
    """A document tool that only sends GET requests."""

    read_only: bool = True


# --- Documents ---


class HoldedListDocuments(_HoldedDocumentReadTool):
    name: str = "holded_list_documents"
    description: str | None = (
        "List Holded sales and purchase documents of one type: invoices, estimates, orders, delivery notes, purchases "
        "and more, newest first. Filters by contact, status and dates, e.g. unpaid invoices past their due date with "
        "status 'overdue'. Lines are left out: get one document to see them."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_documents(
            document_type: DocumentType = _type_of_document(),
            contact_id: str | None = _optional_id("Only the documents of this contact."),
            number: str | None = Field(
                None,
                min_length=1,
                description="Invoice number, or how it starts. Invoices only, already issued, and without any other "
                "filter. It tolerates typos: check the document_number of what comes back.",
            ),
            status: Literal["pending", "partial", "completed", "outstanding", "overdue", "cancelled", "failed"]
            | None = Field(
                None,
                description="By payment: 'pending' has none, 'partial' some, 'outstanding' is both, 'overdue' is "
                "outstanding past its due date, 'completed' is paid. On an estimate, 'completed' is accepted and "
                "'failed' is rejected.",
            ),
            approval_status: Literal["draft", "approved"] | None = Field(None, description="Drafts or approved ones."),
            start_date: str | None = Field(None, description="Issued on or after this day (YYYY-MM-DD)."),
            end_date: str | None = Field(None, description="Issued on or before this day, included."),
            due_from: str | None = Field(None, description="Due on or after this day. Invoices and purchases only."),
            due_to: str | None = Field(None, description="Due on or before this day. Invoices and purchases only."),
            sort: Literal["date", "-date", "due_date", "-due_date", "total", "-total"] = Field(
                "-date", description="A leading '-' puts the highest or latest first."
            ),
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            document = _document(self, document_type)
            what = f"the list of {document.path.replace('-', ' ')}"
            scope = f"{document.scope}.read"
            issued = _days(start_date=start_date, end_date=end_date)
            due = _days(due_date_start=due_from, due_date_end=due_to)
            filters = _given(contact_id=contact_id, status=status, approval_status=approval_status, **issued, **due)
            if number is not None:
                if document_type != "invoice" or filters or sort != "-date":
                    raise ValueError("number finds invoices, and cannot be combined with other filters or an order.")
                params = {"document_number": number, "limit": limit, "cursor": cursor}
                return await _page(await _key(self), "invoices/find-by-number", what, scope, _DOCUMENT_SUMMARY, params)
            unsupported = {
                "approval_status": approval_status is not None and "approval_status" not in document.filters,
                "due_from and due_to": any(due.values()) and "due_date" not in document.filters,
                "status 'outstanding'": status == "outstanding" and "outstanding" not in document.filters,
                "sorting by due date": "due_date" in sort and "sort_due_date" not in document.filters,
                "sorting": sort != "-date" and "sort" not in document.filters,
            }
            if refused := [name for name, is_refused in unsupported.items() if is_refused]:
                raise ValueError(f"Holded has no {refused[0]} for a {document_type}.")
            # Purchase refunds have no order to choose. They come newest first.
            order = sort.replace("due_date", "dueDate") if "sort" in document.filters else None
            params = {**filters, "sort": order, "limit": limit, "cursor": cursor}
            return await _page(await _key(self), document.path, what, scope, _DOCUMENT_SUMMARY, params)

        super().__init__(handler=_list_documents, **kwargs)


class HoldedGetDocument(_HoldedDocumentReadTool):
    name: str = "holded_get_document"
    description: str | None = (
        "Get one Holded document whole: lines, taxes, payments, whether it is a draft, and the document it came from."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_document(
            document_type: DocumentType = _type_of_document(), document_id: str = _identifier("document")
        ) -> Any:
            document = _document(self, document_type)
            stored = await _read_document(await _key(self), document_type, document, document_id)
            # Deprecated copies of shipping_address.
            return {name: value for name, value in stored.items() if name not in ("shipping", "shipping_data")}

        super().__init__(handler=_get_document, **kwargs)


class HoldedGetDocumentPdf(_HoldedDocumentReadTool):
    name: str = "holded_get_document_pdf"
    description: str | None = (
        "Download the PDF of a Holded sales document or purchase order, as Holded prints it now. Purchase invoices "
        "have none: Holded keeps the supplier's file as an attachment."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_document_pdf(
            document_type: DocumentType = _type_of_document(), document_id: str = _identifier("document")
        ) -> Any:
            document = _document(self, document_type, "pdf")
            what = f"the PDF of the {document_type} {document_id}"
            response = await _send(
                await _key(self),
                "GET",
                f"{document.single}/{document_id}/pdf",
                what,
                f"{document.scope}.read",
                accept="application/pdf, application/json",
            )
            if not response.content.startswith(b"%PDF"):
                raise HoldedError(f"{what} came back as something else.", status=response.status_code)
            return File(response.content, extension=".pdf", name=f"{document_type}-{document_id}.pdf")

        super().__init__(handler=_get_document_pdf, **kwargs)


class HoldedCreateDocument(_HoldedDocumentTool):
    name: str = "holded_create_document"
    description: str | None = (
        "Create a Holded document for an existing contact, as a draft: it is not issued, sent or charged. Accounts "
        "set to approve on saving issue it at once, and the answer says so. Check the total and tax it returns. "
        "To turn one document into another, such as an estimate into an invoice, use holded_convert_document."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_document(
            document_type: DocumentType = _type_of_document(),
            date: str = Field(..., description="Issue date (YYYY-MM-DD)."),
            lines: list[HoldedLine] = Field(..., min_length=1, description="What is sold or bought."),
            contact_id: str | None = _optional_id(
                "Customer or supplier, from holded_list_contacts. Only a sales_receipt or a receipt_note can go "
                "without one."
            ),
            due_date: str | None = Field(None, description="Payment due date (YYYY-MM-DD)."),
            description: str | None = Field(None, description="Short text that identifies the document."),
            notes: str | None = Field(None, description="Internal notes, for the team only."),
            body: str | None = Field(None, description="Text printed on the document. Not on every type."),
            discount_percent: float | None = Field(
                None, ge=0, le=100, description="Discount on the whole document, as a percentage."
            ),
            payment_method_id: str | None = Field(None, description=f"Payment method {_setting('payment_methods')}."),
            supplier_number: str | None = Field(
                None,
                description="Purchases only: the number the supplier gave the document. Sales documents take theirs "
                "from the numbering series.",
            ),
            numbering_series_id: str | None = _optional_id(
                f"Numbering series {_setting('numbering_series')}. The default one if left out."
            ),
            warehouse_id: str | None = _optional_id("Warehouse whose stock it moves."),
            sales_channel_id: str | None = _optional_id(f"Sales account {_setting('sales_accounts')}."),
            currency: str | None = Field(None, pattern=_CURRENCY, description="ISO 4217, if not the account's."),
            exchange_rate: float | None = Field(
                None, gt=0, allow_inf_nan=False, description="Units of that currency for one of the account's."
            ),
            language: str | None = Field(None, pattern=r"^[a-z]{2}$", description="ISO 639-1, e.g. 'es'."),
            tags: list[str] | None = None,
        ) -> Any:
            document = _document(self, document_type)
            if contact_id is None and document_type not in _CONTACT_OPTIONAL:
                raise ValueError(f"A {document_type} needs a contact_id.")
            if exchange_rate is not None and currency is None:
                raise ValueError("exchange_rate needs a currency.")
            special = _given(
                body=body,
                number=supplier_number,
                number_line_id=numbering_series_id,
                warehouse_id=warehouse_id,
                sales_channel_id=sales_channel_id,
                payment_method_id=payment_method_id,
            )
            _refuse_foreign(document_type, special, document.takes, "take")
            accepted = _INVOICE_LINE_FIELDS if document_type == "invoice" else _LINE_FIELDS | {"service_id"}
            values = _given(
                contact_id=contact_id,
                date=_day("date", date),
                due_date=_day("due_date", due_date) if due_date is not None else None,
                description=description,
                notes=notes,
                discount=discount_percent,
                currency=currency,
                currency_change=exchange_rate,
                language=language,
                tags=tags,
            )
            values |= {"items": _lines(lines, accepted), "default_taxes": _default_taxes(lines)}
            key = await _key(self)
            created = await _create(
                key, document.single, f"the new {document_type}", f"{document.scope}.write", values | special
            )
            return await _new_document(key, document_type, created)

        super().__init__(handler=_create_document, **kwargs)


class HoldedUpdateDocument(_HoldedDocumentTool):
    name: str = "holded_update_document"
    description: str | None = (
        "Change a Holded document. Invoices, sales receipts, credit notes and receipt notes only while they are "
        "drafts: once issued they are corrected with a credit note. Every type takes date, due_date and lines; the "
        "rest depends on it. In the answer, 'also_changed' is what moved without being asked, and 'may_be_reset' what "
        "Holded does not return and an update may clear: tell the user if either has something that matters."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_document_handler(
            document_type: DocumentType = _type_of_document(),
            document_id: str = _identifier("document"),
            date: str | None = Field(None, description="New issue date (YYYY-MM-DD)."),
            due_date: str | None = Field(None, description="New due date (YYYY-MM-DD)."),
            lines: list[HoldedLine] | None = Field(
                None, min_length=1, description="All the lines it must have. They replace the ones it has."
            ),
            contact_id: str | None = _optional_id("New contact. Invoices and purchase receipts only."),
            description: str | None = Field(None, description="Invoices and purchase receipts only."),
            notes: str | None = Field(None, description="Internal notes. Invoices and purchase receipts only."),
            body: str | None = Field(None, description="Text printed on it. Invoices and estimates only."),
            discount_percent: float | None = Field(
                None, ge=0, le=100, description="Discount on the total. Invoices and purchase receipts only."
            ),
            tax_included: bool | None = Field(None, description="Whether prices include taxes. Estimates only."),
            payment_method_id: str | None = Field(None, description="Invoices and purchase receipts only."),
            supplier_number: str | None = Field(None, description="The supplier's number. Purchase documents only."),
            numbering_series_id: str | None = _optional_id("Invoices and purchases only."),
            warehouse_id: str | None = _optional_id("Invoices only."),
            sales_channel_id: str | None = _optional_id("Invoices only."),
            design_id: str | None = _optional_id("Template it is printed with. Sales documents only."),
            tags: list[str] | None = Field(None, description="All its tags. Invoices and purchase receipts only."),
        ) -> Any:
            document = _document(self, document_type)
            if not document.updates:
                raise ValueError(f"Holded does not update a {document_type}.")
            with_service = {"service_id"} if document_type == "purchase_receipt" else set()
            accepted = _INVOICE_LINE_FIELDS if document_type == "invoice" else _LINE_FIELDS | with_service
            changes = _given(
                date=_day("date", date) if date is not None else None,
                due_date=_day("due_date", due_date) if due_date is not None else None,
                items=_lines(lines, accepted) if lines is not None else None,
                contact_id=contact_id,
                description=description,
                notes=notes,
                body=body,
                discount=discount_percent,
                tax_included=tax_included,
                payment_method_id=payment_method_id,
                number=supplier_number,
                number_line_id=numbering_series_id,
                warehouse_id=warehouse_id,
                sales_channel_id=sales_channel_id,
                design_id=design_id,
                tags=tags,
            )
            if not changes:
                raise ValueError("Nothing to change: give at least one field.")
            _refuse_foreign(document_type, changes, document.updates, "change")
            if untaxed := [line.name for line in lines or [] if line.kind == "item" and line.taxes is None]:
                raise ValueError(f"Give the taxes of the line {untaxed[0]!r}: an update has no default for them.")
            return await _update_document(await _key(self), document_type, document, document_id, changes)

        super().__init__(handler=_update_document_handler, **kwargs)


class HoldedApproveDocument(_HoldedDocumentTool):
    name: str = "holded_approve_document"
    description: str | None = (
        "Approve a draft Holded document. For an invoice, sales receipt, credit note or receipt note this issues it: "
        "it gets its final number and counts for accounting and taxes, and an account that reports its invoices to the "
        "tax agency (Veri*Factu) reports it. It cannot be undone, edited or deleted afterwards."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _approve_document(
            document_type: DocumentType = _type_of_document(), document_id: str = _identifier("document")
        ) -> Any:
            document = _document(self, document_type, "approve")
            key = await _key(self)
            stored = await _read_document(key, document_type, document, document_id)
            if _is_approved(stored):  # approving again would set a new approval date
                return {**_state(stored), "changed": False}
            what = f"the {document_type} {document_id}"
            path = f"{document.single}/{document_id}/approve"
            await _write(key, "POST", path, what, f"{document.scope}.write")
            state = await _state_after(key, document_type, document, document_id, done="approved")
            return {**state, "changed": True}

        super().__init__(handler=_approve_document, **kwargs)


class HoldedSendDocument(_HoldedDocumentTool):
    name: str = "holded_send_document"
    description: str | None = (
        "Email a Holded sales document or purchase order to its contact, from Holded. An invoice, sales receipt, "
        "credit note or receipt note must be approved first."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _send_document(
            document_type: DocumentType = _type_of_document(),
            document_id: str = _identifier("document"),
            emails: list[str] | None = Field(
                None, description="Who gets it. Left out, the addresses its contact has in Holded."
            ),
            subject: str | None = Field(None, description="The account's template is used if left out."),
            message: str | None = Field(None, description="Text of the email. The account's template if left out."),
            cc: list[str] | None = None,
            bcc: list[str] | None = None,
        ) -> Any:
            document = _document(self, document_type, "send")
            body = _given(
                emails=_emails("emails", emails),
                subject=subject,
                message=message,
                cc=_emails("cc", cc),
                bcc=_emails("bcc", bcc),
            )
            key = await _key(self)
            if document.fiscal and not _is_issued(await _read_document(key, document_type, document, document_id)):
                raise ValueError(
                    f"The {document_type} {document_id} is a draft. Approve it first with holded_approve_document."
                )
            path = f"{document.single}/{document_id}/send"
            await _write(key, "POST", path, f"the {document_type} {document_id}", f"{document.scope}.write", body)
            return {"id": document_id, "sent": True, "emails": emails or "the addresses of its contact"}

        super().__init__(handler=_send_document, **kwargs)


class HoldedRecordPayment(_HoldedDocumentTool):
    name: str = "holded_record_payment"
    description: str | None = (
        "Record in Holded that an invoice, sales receipt, credit note, receipt note or purchase was paid, in whole or "
        "in part. It moves no money. Repeating it records a second payment."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _record_payment(
            document_type: DocumentType = _type_of_document(),
            document_id: str = _identifier("document"),
            amount: float = Field(
                ...,
                gt=0,
                allow_inf_nan=False,
                description="Amount paid, two decimals at most. What is left is in payments_pending of the document.",
            ),
            date: str = Field(..., description="Day it was paid (YYYY-MM-DD)."),
            currency: str | None = Field(
                None,
                pattern=_CURRENCY,
                description="Currency of the amount: the document's or the account's. The account's if left out.",
            ),
            bank_account_id: str | None = _optional_id(
                "Account it went through, from holded_list_bank_accounts. The default one if left out."
            ),
            description: str | None = None,
        ) -> Any:
            document = _document(self, document_type, "pay")
            body = _given(
                amount=_money("amount", amount),
                date=_day("date", date),
                currency=currency,
                treasury_id=bank_account_id,
                description=description,
            )
            path = f"{document.single}/{document_id}/payments"
            what = f"the {document_type} {document_id}"
            recorded = await _write(await _key(self), "POST", path, what, f"{document.scope}.write", body)
            return {"id": document_id, "amount": body["amount"], "status": recorded.get("status")}

        super().__init__(handler=_record_payment, **kwargs)


class HoldedConvertDocument(_HoldedDocumentTool):
    name: str = "holded_convert_document"
    description: str | None = (
        "Make a new Holded draft out of another document and link them: an estimate into a sales order or an invoice, "
        "a sales order into a waybill, an issued invoice into the credit note that corrects it. The source does not "
        "change. For a part of it, convert it and then update the lines of the new one."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _convert_document(
            source_type: ConvertibleType = Field(..., description="Type of the document to start from."),
            source_id: str = _identifier("document to start from"),
            target_type: ConvertibleType = Field(..., description="Type of the new one."),
            date: str | None = Field(None, description="Issue date of the new one (YYYY-MM-DD)."),
            due_date: str | None = Field(None, description="Due date of the new one (YYYY-MM-DD)."),
            description: str | None = None,
            notes: str | None = Field(None, description="Internal notes of the new one."),
            numbering_series_id: str | None = _optional_id(f"Numbering series {_setting('numbering_series')}."),
        ) -> Any:
            source, target = _document(self, source_type), _document(self, target_type)
            body = _given(
                source_type=source.api_name,
                source_id=source_id,
                target_type=target.api_name,
                draft=True,
                date=_day("date", date) if date is not None else None,
                due_date=_day("due_date", due_date) if due_date is not None else None,
                description=description,
                notes=notes,
                number_line_id=numbering_series_id,
            )
            key = await _key(self)
            what = f"the {target_type} from the {source_type} {source_id}"
            created = await _create(key, "documents/convert", what, "sales:invoices.write", body)
            return await _new_document(key, target_type, created)

        super().__init__(handler=_convert_document, **kwargs)


class HoldedCancelDocument(_HoldedDocumentTool):
    name: str = "holded_cancel_document"
    description: str | None = (
        "Cancel (anular) a Holded invoice or sales order. A cancelled invoice admits no more edits or payments, and one "
        "already paid cannot be cancelled. A cancelled sales order releases the stock it had reserved."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _cancel_document(
            document_type: Literal["invoice", "sales_order"] = Field(..., description="Type of the document."),
            document_id: str = _identifier("document"),
        ) -> Any:
            document = _document(self, document_type, "cancel")
            path = f"{document.single}/{document_id}/cancel"
            what = f"the {document_type} {document_id}"
            await _write(await _key(self), "POST", path, what, f"{document.scope}.write")
            return {"id": document_id, "cancelled": True}

        super().__init__(handler=_cancel_document, **kwargs)


class HoldedDeleteDocument(_HoldedDocumentTool):
    name: str = "holded_delete_document"
    description: str | None = (
        "Delete a Holded document for good, with the payments recorded on it. Holded refuses it for an issued invoice, "
        "sales receipt, credit note or receipt note."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _delete_document(
            document_type: DocumentType = _type_of_document(), document_id: str = _identifier("document")
        ) -> Any:
            document = _document(self, document_type, "delete")
            what = f"the {document_type} {document_id}"
            path = f"{document.single}/{document_id}"
            try:
                await _write(await _key(self), "DELETE", path, what, f"{document.scope}.write")
            except HoldedError as exc:
                if exc.status == 422 and document.fiscal:
                    message = f"{exc} Once issued it is corrected with a credit note, not deleted."
                    raise HoldedError(message, status=422) from None
                raise
            return {"id": document_id, "deleted": True}

        super().__init__(handler=_delete_document, **kwargs)


class HoldedAnswerEstimate(_HoldedTool):
    name: str = "holded_answer_estimate"
    description: str | None = "Record in Holded that the customer accepted or rejected an estimate."

    def __init__(self, **kwargs: Any) -> None:
        async def _answer_estimate(
            estimate_id: str = _identifier("estimate"),
            answer: Literal["accepted", "rejected"] = Field(..., description="What the customer decided."),
            answered_by: str | None = Field(None, description="Name of the person who decided."),
            comment: str | None = Field(None, description="What they said."),
        ) -> Any:
            action = "accept" if answer == "accepted" else "reject"
            what = f"the estimate {estimate_id}"
            path = f"estimates/{estimate_id}/{action}"
            body = _given(name=answered_by, comment=comment)
            await _write(await _key(self), "POST", path, what, "sales:estimates.write", body)
            return {"id": estimate_id, "answer": answer}

        super().__init__(handler=_answer_estimate, **kwargs)


# --- Contacts ---

ContactType = Literal["client", "supplier", "debtor", "creditor", "lead"]


class HoldedListContacts(_HoldedReadTool):
    name: str = "holded_list_contacts"
    description: str | None = (
        "Search Holded contacts, customers and suppliers alike, by name or by an exact tax number, email, phone or "
        "reference. Get their id here before creating a document."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_contacts(
            name: str | None = Field(
                None,
                min_length=1,
                description="Name, or how its words start, ignoring case and accents. Without any other filter.",
            ),
            tax_number: str | None = Field(None, description="Exact NIF or CIF."),
            email: str | None = Field(None, description="Exact email address."),
            phone: str | None = Field(None, description="Exact landline number, as stored."),
            mobile: str | None = Field(None, description="Exact mobile number, as stored."),
            custom_id: str | None = Field(None, description="Your own reference for the contact."),
            contact_type: ContactType | None = Field(None, description="Only the contacts of this type."),
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            filters = _given(
                code=tax_number, email=email, phone=phone, mobile=mobile, custom_id=custom_id, type=contact_type
            )
            if name is not None and filters:
                raise ValueError("Holded searches by name on its own. Leave the other filters out.")
            path = "contacts/search" if name is not None else "contacts"
            params = filters | {"name": name, "limit": limit, "cursor": cursor}
            return await _page(
                await _key(self), path, "the list of contacts", "contacts:contacts.read", _CONTACT_SUMMARY, params
            )

        super().__init__(handler=_list_contacts, **kwargs)


class HoldedGetContact(_HoldedReadTool):
    name: str = "holded_get_contact"
    description: str | None = (
        "Get a Holded contact whole: addresses, contact people, accounting accounts, bank details, and the taxes, "
        "payment method and due days its documents take by default."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_contact(contact_id: str = _identifier("contact")) -> Any:
            what = f"the contact {contact_id}"
            return await _get(await _key(self), f"contacts/{contact_id}", what, "contacts:contacts.read")

        super().__init__(handler=_get_contact, **kwargs)


def _contact_values(
    tax_number: str | None,
    contact_type: str | None,
    address: HoldedAddress | None,
    due_days: int | None,
    payment_method_id: str | None,
    sales_taxes: list[str] | None,
    purchase_taxes: list[str] | None,
    **values: Any,
) -> dict[str, Any]:
    defaults = _given(
        due_days=due_days, payment_method=payment_method_id, sales_tax=sales_taxes, purchases_tax=purchase_taxes
    )
    return _given(
        **values,
        code=tax_number,
        type=contact_type,
        bill_address=(address.model_dump(exclude_none=True) or None) if address is not None else None,
        defaults=defaults or None,
    )


class HoldedCreateContact(_HoldedTool):
    name: str = "holded_create_contact"
    description: str | None = (
        "Create a customer, supplier or lead in Holded. If the tax number already belongs to a contact it stops and "
        "says which. Bank details are not set here."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_contact(
            name: str = Field(..., min_length=1, description="Legal name of the company, or full name of the person."),
            contact_type: ContactType | None = Field(None, description="Left out, the contact has no type."),
            is_person: bool = Field(False, description="True for a person, False for a company."),
            tax_number: str | None = Field(None, description="NIF or CIF."),
            vat_number: str | None = Field(None, description="EU VAT number, for intra-community operations."),
            trade_name: str | None = Field(None, description="Commercial name, if it is not the legal one."),
            email: str | None = Field(None, description="Several can go, separated by commas. The first is the main."),
            phone: str | None = None,
            mobile: str | None = None,
            website: str | None = None,
            address: HoldedAddress | None = Field(None, description="Billing address."),
            custom_id: str | None = Field(None, description="Your own reference for the contact."),
            tags: list[str] | None = None,
            due_days: int | None = Field(None, ge=0, description="Days to pay, for its new documents."),
            payment_method_id: str | None = Field(
                None, description=f"Default payment method {_setting('payment_methods')}."
            ),
            sales_taxes: list[str] | None = Field(None, description="Default tax keys when selling to it."),
            purchase_taxes: list[str] | None = Field(None, description="Default tax keys when buying from it."),
            allow_duplicate: bool = Field(
                False, description="Create it even if another contact has the same tax number, e.g. another branch."
            ),
        ) -> Any:
            body = _contact_values(
                tax_number,
                contact_type,
                address,
                due_days,
                payment_method_id,
                sales_taxes,
                purchase_taxes,
                name=name,
                is_person=is_person,
                vat_number=vat_number,
                trade_name=trade_name,
                email=email,
                phone=phone,
                mobile=mobile,
                website=website,
                custom_id=custom_id,
                tags=tags,
            )
            key = await _key(self)
            if tax_number is not None and not allow_duplicate:
                what, scope = "the list of contacts", "contacts:contacts.read"
                found = _records(await _get(key, "contacts", what, scope, {"code": tax_number, "limit": 1}), what)
                if found:
                    raise ValueError(
                        f"That tax number already belongs to the contact {found[0].get('id')} "
                        f"({found[0].get('name')}). Use it, or pass allow_duplicate to have two."
                    )
            created = await _create(key, "contacts", f"the contact {name!r}", "contacts:contacts.write", body)
            return {"id": created, "name": name}

        super().__init__(handler=_create_contact, **kwargs)


class HoldedUpdateContact(_HoldedTool):
    name: str = "holded_update_contact"
    description: str | None = (
        "Change some fields of a Holded contact and leave the rest alone. An empty text clears a field. Bank details "
        "are not changed here."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_contact(
            contact_id: str = _identifier("contact"),
            name: str | None = Field(None, min_length=1),
            contact_type: ContactType | None = None,
            is_person: bool | None = None,
            tax_number: str | None = Field(None, description="NIF or CIF."),
            vat_number: str | None = Field(None, description="EU VAT number."),
            trade_name: str | None = None,
            email: str | None = Field(None, description="Replaces every address it has. Separate several by commas."),
            phone: str | None = None,
            mobile: str | None = None,
            website: str | None = None,
            address: HoldedAddress | None = Field(None, description="Only the parts given change."),
            custom_id: str | None = Field(None, description="Your own reference for the contact."),
            add_tags: list[str] | None = Field(None, description="Tags to add to the ones it has."),
            remove_tags: list[str] | None = Field(None, description="Tags to take away."),
            due_days: int | None = Field(None, ge=0, description="Days to pay, for its new documents."),
            payment_method_id: str | None = Field(None, description="Default payment method."),
            sales_taxes: list[str] | None = Field(None, description="Default tax keys when selling to it."),
            purchase_taxes: list[str] | None = Field(None, description="Default tax keys when buying from it."),
        ) -> Any:
            body = _contact_values(
                tax_number,
                contact_type,
                address,
                due_days,
                payment_method_id,
                sales_taxes,
                purchase_taxes,
                name=name,
                is_person=is_person,
                vat_number=vat_number,
                trade_name=trade_name,
                email=email,
                phone=phone,
                mobile=mobile,
                website=website,
                custom_id=custom_id,
                add_tags=add_tags,
                remove_tags=remove_tags,
            )
            if not body:
                raise ValueError("Nothing to change: give at least one field.")
            what = f"the contact {contact_id}"
            await _write(await _key(self), "PATCH", f"contacts/{contact_id}", what, "contacts:contacts.write", body)
            return {"id": contact_id, "changed": sorted(body)}

        super().__init__(handler=_update_contact, **kwargs)


# --- Products and stock ---


class HoldedListProducts(_HoldedReadTool):
    name: str = "holded_list_products"
    description: str | None = "List the products of the Holded catalog, or search them by name, with price and stock."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_products(
            name: str | None = Field(None, min_length=1, description="Name to search for in the whole catalog."),
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            params = {"name": name, "limit": limit, "cursor": cursor}
            return await _page(
                await _key(self),
                "products",
                "the list of products",
                "inventory:products.read",
                _PRODUCT_SUMMARY,
                params,
            )

        super().__init__(handler=_list_products, **kwargs)


class HoldedGetProduct(_HoldedReadTool):
    name: str = "holded_get_product"
    description: str | None = (
        "Get a Holded product whole: prices, taxes, variants, price lists and the stock in each warehouse."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_product(product_id: str = _identifier("product")) -> Any:
            what = f"the product {product_id}"
            return await _get(await _key(self), f"products/{product_id}", what, "inventory:products.read")

        super().__init__(handler=_get_product, **kwargs)


class HoldedCreateProduct(_HoldedTool):
    name: str = "holded_create_product"
    description: str | None = (
        "Create a simple product in the Holded catalog. Products with variants, lots, serial numbers or packs are "
        "created in Holded."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_product(
            name: str = Field(..., min_length=1),
            price: float | None = Field(None, ge=0, allow_inf_nan=False, description="Sale price before taxes."),
            taxes: list[str] | None = Field(None, description="Sales tax keys from holded_list_taxes."),
            sku: str | None = None,
            barcode: str | None = None,
            description: str | None = None,
            cost: float | None = Field(None, ge=0, allow_inf_nan=False, description="Cost per unit."),
            purchase_price: float | None = Field(None, ge=0, allow_inf_nan=False, description="What it is bought for."),
            weight: float | None = Field(None, ge=0, allow_inf_nan=False),
            has_stock: bool = Field(True, description="Whether Holded keeps its stock."),
            stock: float | None = Field(None, ge=0, allow_inf_nan=False, description="Units to start with."),
            warehouse_id: str | None = _optional_id("Default warehouse."),
            for_sale: bool = True,
            for_purchase: bool = True,
            tags: list[str] | None = None,
        ) -> Any:
            if stock is not None and not has_stock:
                raise ValueError("stock needs has_stock.")
            prices = _given(price=price, cost=cost, purchase_price=purchase_price)
            body = {
                "name": name,
                "kind": "simple",
                "has_stock": has_stock,
                "for_sale": for_sale,
                "for_purchase": for_purchase,
                **{field: _plain(value) for field, value in prices.items()},
                **_given(
                    taxes=taxes,
                    sku=sku,
                    barcode=barcode,
                    description=description,
                    weight=weight,
                    stock=stock,
                    warehouse_id=warehouse_id,
                    tags=tags,
                ),
            }
            what = f"the product {name!r}"
            created = await _create(await _key(self), "products", what, "inventory:products.write", body)
            return {"id": created, "name": name}

        super().__init__(handler=_create_product, **kwargs)


class HoldedUpdateProduct(_HoldedTool):
    name: str = "holded_update_product"
    description: str | None = (
        "Change a simple Holded product or a pack. Stock has its own tool. Products with variants, lots or serial "
        "numbers are refused, because an update would replace them all."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_product(
            product_id: str = _identifier("product"),
            name: str | None = Field(None, min_length=1),
            price: float | None = Field(None, ge=0, allow_inf_nan=False, description="Sale price before taxes."),
            taxes: list[str] | None = Field(None, description="Sales tax keys. They replace the ones it has."),
            sku: str | None = None,
            barcode: str | None = None,
            description: str | None = None,
            cost: float | None = Field(None, ge=0, allow_inf_nan=False, description="Cost per unit."),
            purchase_price: float | None = Field(None, ge=0, allow_inf_nan=False, description="What it is bought for."),
            weight: float | None = Field(None, ge=0, allow_inf_nan=False),
            warehouse_id: str | None = _optional_id("Default warehouse."),
            for_sale: bool | None = None,
            for_purchase: bool | None = None,
            archived: bool | None = None,
            tags: list[str] | None = Field(None, description="They replace the ones it has."),
        ) -> Any:
            prices = _given(price=price, cost=cost, purchase_price=purchase_price)
            changes = {field: _plain(value) for field, value in prices.items()} | _given(
                name=name,
                taxes=taxes,
                sku=sku,
                barcode=barcode,
                description=description,
                weight=weight,
                warehouse_id=warehouse_id,
                for_sale=for_sale,
                for_purchase=for_purchase,
                archived=archived,
                tags=tags,
            )
            if not changes:
                raise ValueError("Nothing to change: give at least one field.")
            key = await _key(self)
            what, path = f"the product {product_id}", f"products/{product_id}"
            stored = await _get(key, path, what, "inventory:products.read", exact=True)
            if stored.get("kind") not in ("simple", "pack"):
                raise ValueError(
                    f"An update would replace the {stored.get('kind')} of {what}, which Holded does not return whole. "
                    "Change it in Holded."
                )
            body = {field: stored[field] for field in _PRODUCT_FIELDS if stored.get(field) is not None}
            for field in ("price", "cost", "purchase_price", "weight"):
                number = _decimal(body.pop(field, None))
                if number is not None:
                    body[field] = float(number) if field == "weight" else _plain(number)
            if packed := stored.get("pack_items"):
                body["pack_items"] = [
                    {"product_selection": item["product_selection"], "units": float(item["units"])} for item in packed
                ]
            if attributes := stored.get("attributes"):
                body["attributes"] = [{"id": item["id"], "value": item["value"]} for item in attributes]
            await _write(key, "PUT", path, what, "inventory:products.write", body | changes)
            return {"id": product_id, "changed": sorted(changes)}

        super().__init__(handler=_update_product, **kwargs)


class HoldedGetProductStock(_HoldedReadTool):
    name: str = "holded_get_product_stock"
    description: str | None = (
        "Get the stock of a Holded product: total, reserved by pending sales orders, available to sell, on its way "
        "from purchase orders, and how much there is in each warehouse and of each variant."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_product_stock(product_id: str = _identifier("product")) -> Any:
            what = f"the stock of the product {product_id}"
            return await _get(await _key(self), f"products/{product_id}/stock", what, "inventory:products.read")

        super().__init__(handler=_get_product_stock, **kwargs)


class HoldedAdjustStock(_HoldedTool):
    name: str = "holded_adjust_stock"
    description: str | None = (
        "Add units to, or remove them from, the stock of a Holded product in one warehouse. It is a difference, not "
        "the new total, so repeating it moves the stock twice."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _adjust_stock(
            product_id: str = _identifier("product"),
            warehouse_id: str = _identifier("warehouse, from holded_list_warehouses"),
            change: float = Field(
                ..., allow_inf_nan=False, description="Units to add, or to remove if negative. E.g. -3."
            ),
            variant_id: str | None = _optional_id("Required for a product with variants, lots or serial numbers."),
            reason: str | None = Field(None, description="Why it changes, kept with the movement."),
        ) -> Any:
            if change == 0:
                raise ValueError("change is 0: there is nothing to adjust.")
            body = _given(warehouse_id=warehouse_id, variant_id=variant_id, stock_variation=change, description=reason)
            what = f"the stock of the product {product_id}"
            path = f"products/{product_id}/stock"
            await _write(await _key(self), "PUT", path, what, "inventory:products.write", body)
            return {"product_id": product_id, "warehouse_id": warehouse_id, "change": change}

        super().__init__(handler=_adjust_stock, **kwargs)


class HoldedListWarehouses(_HoldedReadTool):
    name: str = "holded_list_warehouses"
    description: str | None = "List the warehouses of the Holded account, with their address and which is the default."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_warehouses(limit: int = _limit()) -> Any:
            what = "the list of warehouses"
            content = await _get(await _key(self), "warehouses", what, "inventory:warehouses.read")
            fields = ("id", "name", "default", "address", "email", "phone", "notes")
            return _first([_pick(record, fields) for record in _records(content, what)], limit)

        super().__init__(handler=_list_warehouses, **kwargs)


class HoldedListWarehouseStock(_HoldedReadTool):
    name: str = "holded_list_warehouse_stock"
    description: str | None = (
        "List the units of each product in one Holded warehouse, fewest first in each page, e.g. to find what is running "
        "out. Products come by id: their names are in holded_get_product."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_warehouse_stock(
            warehouse_id: str = _identifier("warehouse, from holded_list_warehouses"),
            at_most: float | None = Field(None, description="Only products with this many units or fewer."),
            product_ids: list[str] | None = Field(None, min_length=1, description="Only these products."),
            limit: int = Field(
                50, ge=1, le=200, description="Records to return of each page. If matches_in_page is more, raise it."
            ),
            cursor: str | None = _cursor(),
        ) -> Any:
            what = f"the stock of the warehouse {warehouse_id}"
            path = f"warehouses/{warehouse_id}/stock"
            params = {"cursor": cursor}
            content = await _get(await _key(self), path, what, "inventory:warehouses.read", params)
            found = [
                (units, _pick(record, ("product_id", "variant_id", "stock")))
                for record in _records(content, what)
                if (units := _decimal(record.get("stock"))) is not None
                and (at_most is None or units <= Decimal(str(at_most)))
                and (product_ids is None or record.get("product_id") in product_ids)
            ]
            items = [record for _, record in sorted(found, key=lambda pair: pair[0])]
            has_more = bool(content.get("has_more"))
            return {
                "items": items[:limit],
                "count": min(len(items), limit),
                "matches_in_page": len(items),
                "has_more": has_more,
                "next_cursor": content.get("cursor") if has_more else None,
            }

        super().__init__(handler=_list_warehouse_stock, **kwargs)


# --- Treasury ---


class HoldedListPayments(_HoldedReadTool):
    name: str = "holded_list_payments"
    description: str | None = (
        "List the money received and paid out recorded in Holded, newest first, with the document each one settles. "
        "What is still owed is in holded_list_documents, with status 'outstanding'."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_payments(
            direction: Literal["received", "paid"] | None = Field(None, description="Collections or payments."),
            start_date: str | None = Field(None, description="On or after this day (YYYY-MM-DD)."),
            end_date: str | None = Field(None, description="On or before this day, included."),
            document_id: str | None = _optional_id("Only those of this document."),
            bank_account_id: str | None = _optional_id("Only those through this account."),
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            fields = (
                "id",
                "date",
                "amount",
                "description",
                "contact_id",
                "contact_name",
                "bank_account_id",
                "document_type",
                "document_id",
                "status",
                "reconciliation_status",
            )
            params = {
                "type": {"received": "collection", "paid": "payment", None: None}[direction],
                **_days(start_date=start_date, end_date=end_date),
                "document_id": document_id,
                "banking_account_id": bank_account_id,
                "limit": limit,
                "cursor": cursor,
            }
            return await _page(
                await _key(self), "payments", "the list of payments", "accounting:payments.read", fields, params
            )

        super().__init__(handler=_list_payments, **kwargs)


class HoldedListBankAccounts(_HoldedReadTool):
    name: str = "holded_list_bank_accounts"
    description: str | None = "List the bank accounts, cards, gateways and cash boxes in Holded, with their balance."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_bank_accounts(
            account_type: Literal["bank", "card", "gateway", "cash"] | None = Field(
                None, description="Only this type."
            ),
            include_archived: bool = False,
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            fields = (
                "id",
                "name",
                "type",
                "currency",
                "balance",
                "iban",
                "archived",
                "synced_at",
                "transactions_pending_to_reconcile",
            )
            archived = None if include_archived else "false"
            params = {"type": account_type, "archived": archived, "limit": limit, "cursor": cursor}
            what = "the list of bank accounts"
            return await _page(await _key(self), "treasury/accounts", what, "accounting:banks.read", fields, params)

        super().__init__(handler=_list_bank_accounts, **kwargs)


class HoldedListBankMovements(_HoldedReadTool):
    name: str = "holded_list_bank_movements"
    description: str | None = (
        "List the movements of a bank account as the bank reported them to Holded, newest first, and whether each is "
        "reconciled. A cash box has none here."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_bank_movements(
            bank_account_id: str = _identifier("bank account, from holded_list_bank_accounts"),
            start_date: str | None = Field(None, description="Value date on or after this day (YYYY-MM-DD)."),
            end_date: str | None = Field(None, description="Value date on or before this day, included."),
            status: Literal["pending", "partial", "reconciled", "forced_reconciled"] | None = Field(
                None, description="By reconciliation. 'forced_reconciled' was marked by hand."
            ),
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            fields = (
                "id",
                "booking_date",
                "value_date",
                "description",
                "note",
                "amount",
                "currency",
                "balance",
                "status",
                "reconciled_amount",
            )
            days = _days(start_date=start_date, end_date=end_date)
            params = {**days, "status": status, "limit": limit, "cursor": cursor}
            what = f"the movements of the bank account {bank_account_id}"
            path = f"treasury/accounts/{bank_account_id}/bank-movements"
            return await _page(await _key(self), path, what, "accounting:banks.read", fields, params)

        super().__init__(handler=_list_bank_movements, **kwargs)


# --- Accounting and settings ---


class HoldedListTaxes(_HoldedReadTool):
    name: str = "holded_list_taxes"
    description: str | None = (
        "List the active taxes of the Holded account: VAT, withholdings, surcharges and exemptions. Their 'key' is "
        "what document lines and products take."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_taxes(
            scope: Literal["sales", "purchases"] | None = Field(None, description="Taxes to sell or to buy with."),
            text: str | None = Field(None, description="Part of the name or key, e.g. 'IVA 21' or 'ret'."),
            limit: int = _limit(200),
        ) -> Any:
            what = "the list of taxes"
            content = await _get(await _key(self), "taxes", what, "accounting:taxes.read")
            wanted = (text or "").casefold()
            fields = ("key", "name", "amount", "scope", "group", "type")
            found = [
                _pick(tax, fields)
                for tax in _records(content, what)
                if tax.get("status") is not False
                and (scope is None or tax.get("scope") == scope)
                and wanted in f"{tax.get('name')} {tax.get('key')}".casefold()
            ]
            return _first(found, limit)

        super().__init__(handler=_list_taxes, **kwargs)


class HoldedListAccounts(_HoldedReadTool):
    name: str = "holded_list_accounts"
    description: str | None = (
        "List the accounting accounts of the Holded chart, with their debit, credit and balance, by name or number."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_accounts(
            text: str | None = Field(None, description="Part of the name or number, e.g. 'ventas' or '700'."),
            start_date: str | None = Field(None, description="Only accounts used from this day on (YYYY-MM-DD)."),
            end_date: str | None = Field(None, description="Only accounts used up to this day."),
            include_unused: bool = Field(False, description="Also accounts without any movement."),
            include_contact_accounts: bool = Field(
                False, description="Also the account of each customer and supplier. There may be thousands."
            ),
            limit: int = _limit(200),
        ) -> Any:
            what = "the chart of accounts"
            params = {
                "text": text,
                **_days(start_date=start_date, end_date=end_date),
                "include_empty": "true" if include_unused else None,
                "include_contact_accounts": "true" if include_contact_accounts else "false",
            }
            scope = "accounting:chart-of-accounts.read"
            content = await _get(await _key(self), "accounting-accounts", what, scope, params)
            fields = ("id", "number", "name", "group", "debit", "credit", "balance")
            return _first([_pick(record, fields) for record in _records(content, what)], limit)

        super().__init__(handler=_list_accounts, **kwargs)


class HoldedListLedgerEntries(_HoldedReadTool):
    name: str = "holded_list_ledger_entries"
    description: str | None = (
        "List the lines of the Holded daily ledger between two days, or those of one account. Lines with the same "
        "id belong to one entry."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_ledger_entries(
            start_date: str = Field(..., description="First day (YYYY-MM-DD)."),
            end_date: str = Field(..., description="Last day, included."),
            account: int | None = Field(None, ge=1, description="Only lines on this exact account, e.g. 70000000."),
            limit: int = _limit(200),
            cursor: str | None = _cursor(),
        ) -> Any:
            fields = (
                "id",
                "entry_number",
                "line",
                "date",
                "type",
                "description",
                "doc_description",
                "account",
                "debit",
                "credit",
                "tags",
                "checked",
            )
            days = _days(start_date=start_date, end_date=end_date)
            params = {**days, "account": account, "limit": limit, "cursor": cursor}
            what = "the daily ledger"
            return await _page(await _key(self), "ledger-entries", what, "accounting:daily-ledger.read", fields, params)

        super().__init__(handler=_list_ledger_entries, **kwargs)


class HoldedCreateLedgerEntry(_HoldedTool):
    name: str = "holded_create_ledger_entry"
    description: str | None = (
        "Post a manual entry in the Holded daily ledger. Debits and credits must add up to the same. Invoices, "
        "purchases and payments post their own entries: do not repeat them here."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_ledger_entry(
            date: str = Field(..., description="Day of the entry (YYYY-MM-DD)."),
            lines: list[HoldedLedgerLine] = Field(..., min_length=2, description="At least one debit and one credit."),
            notes: str | None = Field(None, description="Text of the entry."),
            contact_id: str | None = _optional_id("Contact the entry is about."),
        ) -> Any:
            posted = []
            for number, line in enumerate(lines, 1):
                if bool(line.debit) == bool(line.credit):
                    raise ValueError(f"Line {number} needs an amount in debit or in credit, and only in one of them.")
                debit, credit = (
                    _money(f"debit of line {number}", line.debit),
                    _money(f"credit of line {number}", line.credit),
                )
                posted.append(
                    {"account": line.account, "debit": debit, "credit": credit}
                    | _given(description=line.description, tags=line.tags)
                )
            debits, credits = (sum(Decimal(line[side]) for line in posted) for side in ("debit", "credit"))
            if debits != credits:
                raise ValueError(f"The entry does not balance: {debits} in debit and {credits} in credit.")
            body = {"date": _day("date", date), "lines": posted} | _given(notes=notes, contact_id=contact_id)
            scope = "accounting:daily-ledger.write"
            created = await _create(await _key(self), "ledger-entries", "the ledger entry", scope, body)
            return {"id": created, "total": str(debits)}

        super().__init__(handler=_create_ledger_entry, **kwargs)


class HoldedListSettings(_HoldedReadTool):
    name: str = "holded_list_settings"
    description: str | None = (
        "List the ids other Holded tools take: payment methods, numbering series of a document type, sales accounts, "
        "expenses accounts, users of the account, or the statuses, types, priorities and tags of project tasks."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_settings(
            kind: Literal[
                "payment_methods", "numbering_series", "sales_accounts", "expenses_accounts", "users", "task_options"
            ] = Field(..., description="What to list."),
            document_type: DocumentType | None = Field(
                None, description="Required for numbering_series: the type of document they number."
            ),
            limit: int = _limit(),
            cursor: str | None = Field(None, description="next_cursor of the previous page, if it had one."),
        ) -> Any:
            if (kind == "numbering_series") != (document_type is not None):
                raise ValueError("document_type goes with numbering_series, and only with it.")
            if document_type == "purchase_receipt":
                raise ValueError("Holded has no numbering series for a purchase_receipt.")
            series = _DOCUMENTS[document_type].api_name if document_type else ""
            account_fields = ("id", "name", "account_num", "archived", "description")
            path, scope, fields = {
                "payment_methods": (
                    "payment-methods",
                    "sales:invoicing-settings.read",
                    ("id", "name", "type", "status", "isDefault", "dueDays", "bankingAccountId"),
                ),
                "numbering_series": (
                    f"numbering-series/{series}",
                    "sales:invoicing-settings.read",
                    ("id", "name", "format", "last", "verifactu_excluded"),
                ),
                "sales_accounts": ("sales-channels", "sales:sales-channels.read", account_fields),
                "expenses_accounts": ("expenses-accounts", "accounting:expenses-accounts.read", account_fields),
                "users": ("account/users", "system:users.read", ("id", "name", "email", "status")),
                "task_options": ("projects/task-settings", "projects:settings.read", ("id", "name", "kind")),
            }[kind]
            key = await _key(self)
            what = f"the list of {kind.replace('_', ' ')}"
            if kind in ("payment_methods", "users"):
                return await _page(key, path, what, scope, fields, {"limit": limit, "cursor": cursor})
            content = await _get(key, path, what, scope)
            if kind == "task_options":
                groups = ("statuses", "types", "priorities", "tags")
                return {group: [_pick(option, fields) for option in content.get(group) or []] for group in groups}
            return _first([_pick(record, fields) for record in _records(content, what)], limit)

        super().__init__(handler=_list_settings, **kwargs)


# --- CRM ---


async def _current_or_previous(
    current: Callable[[], Awaitable[dict[str, Any]]],
    previous: Callable[[], Awaitable[dict[str, Any]]],
    whole: Callable[[], Awaitable[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Read from the current CRM or Projects, or from the previous one on an account that has not been moved.

    Holded answers 403 for that, for a missing permission, and for a funnel or project the key cannot reach. In this
    last case `whole`, the same list without filters, does answer, and the first refusal is the one that matters.
    """
    try:
        return {**await current(), "module": "current"}
    except HoldedError as exc:
        if exc.status != 403:
            raise
        refused = exc
    if whole is not None:
        try:
            await whole()
        except HoldedError as exc:
            if exc.status != 403:
                raise refused from None
        else:
            raise refused
    try:
        return {**await previous(), "module": "previous"}
    except HoldedError as exc:
        raise (refused if exc.status == 403 else exc) from None


class HoldedListFunnels(_HoldedReadTool):
    name: str = "holded_list_funnels"
    description: str | None = (
        "List the sales funnels of the Holded CRM with their stages, the reasons a deal can be lost with and their "
        "custom fields. The ids are needed to create, move or lose a deal."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_funnels(limit: int = _limit(), cursor: str | None = _cursor()) -> Any:
            key = await _key(self)
            what, scope = "the list of funnels", "crm:funnels.read"
            params = {"limit": limit, "cursor": cursor}
            fields = ("id", "name", "stages", "lost_reasons", "custom_fields", "members", "rotting_days")
            return await _current_or_previous(
                lambda: _page(key, "crm/funnels", what, scope, fields, params),
                lambda: _page(key, "funnels", what, scope, ("id", "name", "stages", "archived"), params),
            )

        super().__init__(handler=_list_funnels, **kwargs)


class HoldedListDeals(_HoldedReadTool):
    name: str = "holded_list_deals"
    description: str | None = (
        "List the deals (oportunidades) of the Holded CRM, newest first, by funnel, stage, status, contact, owner or "
        "name. On an account still on the previous CRM only funnel, stage and contact filter, and 'module' says so."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_deals(
            funnel_id: str | None = _optional_id("Only the deals of this funnel, from holded_list_funnels."),
            stage_id: str | None = _optional_id("Only the deals in this stage."),
            status: Literal["open", "won", "lost"] | None = None,
            contact_id: str | None = _optional_id("Only the deals of this person or company."),
            owner_id: str | None = _optional_id("Only the deals of this user."),
            search: str | None = Field(None, min_length=1, max_length=200, description="Text the name contains."),
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            key = await _key(self)
            what, scope = "the list of deals", "crm:deals.read"
            shared = {"funnel_id": funnel_id, "stage_id": stage_id, "contact_id": contact_id}
            shared |= {"limit": limit, "cursor": cursor}
            params = {**shared, "status": status, "owner_id": owner_id, "search": search}

            if any(value is not None for value in (status, owner_id, search)):
                return {**await _page(key, "crm/deals", what, scope, _DEAL_FIELDS, params), "module": "current"}
            return await _current_or_previous(
                lambda: _page(key, "crm/deals", what, scope, _DEAL_FIELDS, params),
                lambda: _page(key, "leads", what, scope, _LEAD_FIELDS, {**shared, "sort": "-created_at"}),
                lambda: _get(key, "crm/deals", what, scope, {"limit": 1}),
            )

        super().__init__(handler=_list_deals, **kwargs)


class HoldedGetDeal(_HoldedReadTool):
    name: str = "holded_get_deal"
    description: str | None = "Get a deal of the Holded CRM with its amount, stage, contacts, owner and custom fields."

    def __init__(self, **kwargs: Any) -> None:
        async def _get_deal(deal_id: str = _identifier("deal")) -> Any:
            key = await _key(self)
            what, scope = f"the deal {deal_id}", "crm:deals.read"
            return await _current_or_previous(
                lambda: _get(key, f"crm/deals/{deal_id}", what, scope),
                lambda: _get(key, f"leads/{deal_id}", what, scope),
                lambda: _get(key, "crm/deals", what, scope, {"limit": 1}),
            )

        super().__init__(handler=_get_deal, **kwargs)


def _deal_values(
    amount: float | None,
    currency: str | None,
    expected_close_date: str | None,
    custom_fields: list[HoldedCustomField] | None,
    **values: Any,
) -> dict[str, Any]:
    if currency is not None and amount is None:
        raise ValueError("currency needs an amount.")
    return _given(
        **values,
        amount=_plain(amount) if amount is not None else None,
        currency=currency,
        expected_close_date=_day("expected_close_date", expected_close_date) if expected_close_date else None,
        custom_fields=[field.model_dump() for field in custom_fields] if custom_fields else None,
    )


class HoldedCreateDeal(_HoldedTool):
    name: str = "holded_create_deal"
    description: str | None = "Create an open deal (oportunidad) in a stage of a funnel of the current Holded CRM."

    def __init__(self, **kwargs: Any) -> None:
        async def _create_deal(
            name: str = Field(..., min_length=1),
            funnel_id: str = _identifier("funnel, from holded_list_funnels"),
            stage_id: str = _identifier("stage of that funnel"),
            amount: float | None = Field(None, ge=0, allow_inf_nan=False, description="Expected value."),
            currency: str | None = Field(None, pattern=_CURRENCY, description="ISO 4217, if not the account's."),
            person_id: str | None = _optional_id("Contact that is a person."),
            company_id: str | None = _optional_id("Contact that is a company."),
            owner_id: str | None = _optional_id(f"User in charge, {_setting('users')}."),
            expected_close_date: str | None = Field(None, description="YYYY-MM-DD."),
            probability: int | None = Field(None, ge=0, le=100, description="If it is not the one of its stage."),
            hot: bool | None = None,
            tags: list[str] | None = None,
            custom_fields: list[HoldedCustomField] | None = Field(
                None, max_length=100, description="Fields of the funnel, by id."
            ),
        ) -> Any:
            body = _deal_values(
                amount,
                currency,
                expected_close_date,
                custom_fields,
                name=name,
                funnel_id=funnel_id,
                stage_id=stage_id,
                person_id=person_id,
                company_id=company_id,
                owner_id=owner_id,
                probability=probability,
                hot=hot,
                tags=tags,
            )
            created = await _create(await _key(self), "crm/deals", f"the deal {name!r}", "crm:deals.write", body)
            return {"id": created, "name": name}

        super().__init__(handler=_create_deal, **kwargs)


class HoldedUpdateDeal(_HoldedTool):
    name: str = "holded_update_deal"
    description: str | None = (
        "Change some fields of a deal of the current Holded CRM and leave the rest alone. Its stage and its outcome "
        "have their own tools."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_deal(
            deal_id: str = _identifier("deal"),
            name: str | None = Field(None, min_length=1),
            amount: float | None = Field(None, ge=0, allow_inf_nan=False, description="Expected value."),
            currency: str | None = Field(None, pattern=_CURRENCY, description="ISO 4217. Needs the amount."),
            person_id: str | None = _optional_id("Contact that is a person."),
            company_id: str | None = _optional_id("Contact that is a company."),
            owner_id: str | None = _optional_id(f"User in charge, {_setting('users')}."),
            expected_close_date: str | None = Field(None, description="YYYY-MM-DD."),
            probability: int | None = Field(None, ge=0, le=100, description="If it is not the one of its stage."),
            hot: bool | None = None,
            tags: list[str] | None = Field(None, description="They replace the ones it has."),
            custom_fields: list[HoldedCustomField] | None = Field(
                None, max_length=100, description="Only the ones given change."
            ),
        ) -> Any:
            body = _deal_values(
                amount,
                currency,
                expected_close_date,
                custom_fields,
                name=name,
                person_id=person_id,
                company_id=company_id,
                owner_id=owner_id,
                probability=probability,
                hot=hot,
                tags=tags,
            )
            if not body:
                raise ValueError("Nothing to change: give at least one field.")
            what = f"the deal {deal_id}"
            await _write(await _key(self), "PATCH", f"crm/deals/{deal_id}", what, "crm:deals.write", body)
            return {"id": deal_id, "changed": sorted(body)}

        super().__init__(handler=_update_deal, **kwargs)


class HoldedMoveDeal(_HoldedTool):
    name: str = "holded_move_deal"
    description: str | None = "Move a deal of the current Holded CRM to another stage of its funnel."

    def __init__(self, **kwargs: Any) -> None:
        async def _move_deal(
            deal_id: str = _identifier("deal"), stage_id: str = _identifier("stage, in the funnel the deal is in")
        ) -> Any:
            what = f"the deal {deal_id}"
            path = f"crm/deals/{deal_id}/move"
            await _write(await _key(self), "POST", path, what, "crm:deals.write", {"stage_id": stage_id})
            return {"id": deal_id, "stage_id": stage_id}

        super().__init__(handler=_move_deal, **kwargs)


class HoldedSetDealStatus(_HoldedTool):
    name: str = "holded_set_deal_status"
    description: str | None = (
        "Close a deal of the current Holded CRM as won or lost, or open it again, which clears why it was lost."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _set_deal_status(
            deal_id: str = _identifier("deal"),
            status: Literal["won", "lost", "open"] = Field(..., description="'open' opens a closed deal again."),
            lost_reason_id: str | None = Field(None, description="One of lost_reasons of its funnel."),
            lost_note: str | None = Field(None, description="Why it was lost."),
        ) -> Any:
            body = _given(lost_reason_id=lost_reason_id, lost_note=lost_note)
            if body and status != "lost":
                raise ValueError("lost_reason_id and lost_note go with status 'lost'.")
            action = {"won": "win", "lost": "lose", "open": "reopen"}[status]
            what = f"the deal {deal_id}"
            path = f"crm/deals/{deal_id}/{action}"
            await _write(await _key(self), "POST", path, what, "crm:deals.write", body or None)
            return {"id": deal_id, "status": status}

        super().__init__(handler=_set_deal_status, **kwargs)


class HoldedAddDealNote(_HoldedTool):
    name: str = "holded_add_deal_note"
    description: str | None = "Add a note to a deal of the current Holded CRM."

    def __init__(self, **kwargs: Any) -> None:
        async def _add_deal_note(
            deal_id: str = _identifier("deal"),
            note: str = Field(..., min_length=1, max_length=20_000, description="Plain text. HTML is removed."),
        ) -> Any:
            what = f"the note on the deal {deal_id}"
            path = f"crm/deals/{deal_id}/notes"
            created = await _create(await _key(self), path, what, "crm:deals.write", {"body": note})
            return {"id": created, "deal_id": deal_id}

        super().__init__(handler=_add_deal_note, **kwargs)


# --- Projects ---


class HoldedListProjects(_HoldedReadTool):
    name: str = "holded_list_projects"
    description: str | None = (
        "List the projects of Holded, by name or status, with their dates, client and progress. A key sees only the "
        "projects open to the whole account."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_projects(
            text: str | None = Field(None, min_length=1, description="Words of the name."),
            status: Literal["not_started", "active", "completed"] | None = None,
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            key = await _key(self)
            what, scope = "the list of projects", "projects:projects.read"
            params = {"text": text, "status": status, "limit": limit, "cursor": cursor}

            if status == "not_started":  # the previous module has other statuses
                page = await _page(key, "projects/projects", what, scope, _PROJECT_FIELDS, params)
                return {**page, "module": "current"}
            return await _current_or_previous(
                lambda: _page(key, "projects/projects", what, scope, _PROJECT_FIELDS, params),
                lambda: _page(key, "projects", what, scope, _PREVIOUS_PROJECT_FIELDS, params),
            )

        super().__init__(handler=_list_projects, **kwargs)


class HoldedListProjectTasks(_HoldedReadTool):
    name: str = "holded_list_project_tasks"
    description: str | None = (
        "List the tasks of a Holded project, by name, assignee, due date or whether they are done. On an account "
        "still on the previous Projects, assignee and due date do not filter, and 'module' says so."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_project_tasks(
            project_id: str = _identifier("project, from holded_list_projects"),
            text: str | None = Field(None, min_length=1, description="Words of the name."),
            only_open: bool = Field(False, description="Leave out the ones already done."),
            assignee_id: str | None = _optional_id(f"User they are assigned to, {_setting('users')}."),
            due_from: str | None = Field(None, description="Due on or after this day (YYYY-MM-DD)."),
            due_to: str | None = Field(None, description="Due on or before this day."),
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            days = _days(due_from=due_from, due_to=due_to)
            key = await _key(self)
            what, scope = f"the list of tasks of the project {project_id}", "projects:projects.read"
            shared = {"project_id": project_id, "text": text, "limit": limit, "cursor": cursor}
            params = {**shared, "open": "true" if only_open else None, "assignee_id": assignee_id, **days}

            if assignee_id is not None or any(days.values()):
                return {**await _page(key, "projects/tasks", what, scope, _TASK_FIELDS, params), "module": "current"}
            previous = {**shared, "status": "open" if only_open else None}
            return await _current_or_previous(
                lambda: _page(key, "projects/tasks", what, scope, _TASK_FIELDS, params),
                lambda: _page(key, "tasks", what, scope, _PREVIOUS_TASK_FIELDS, previous),
                lambda: _get(key, "projects/projects", what, scope, {"limit": 1}),
            )

        super().__init__(handler=_list_project_tasks, **kwargs)


class HoldedCreateProjectTask(_HoldedTool):
    name: str = "holded_create_project_task"
    description: str | None = (
        "Create a task in a project of the current Holded Projects, or a subtask of one of its tasks."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_project_task(
            project_id: str = _identifier("project, from holded_list_projects"),
            name: str = Field(..., min_length=1, max_length=500),
            description: str | None = Field(None, description="Text or HTML."),
            assignee_ids: list[str] | None = Field(
                None, max_length=200, description=f"Users in charge, {_setting('users')}."
            ),
            due_date: str | None = Field(None, description="YYYY-MM-DD."),
            start_date: str | None = Field(None, description="YYYY-MM-DD."),
            status: str | None = Field(None, description=f"Id of a status {_setting('task_options')}."),
            priority: str | None = Field(None, description=f"Id of a priority {_setting('task_options')}."),
            parent_id: str | None = _optional_id("Task of the same project it is a subtask of."),
        ) -> Any:
            body = _given(
                project_id=project_id,
                name=name,
                description=description,
                assignee_ids=assignee_ids,
                due_date=_day("due_date", due_date) if due_date is not None else None,
                start_date=_day("start_date", start_date) if start_date is not None else None,
                status=status,
                priority=priority,
                parent_id=parent_id,
            )
            what = f"the task {name!r}"
            created = await _create(await _key(self), "projects/tasks", what, "projects:projects.write", body)
            return {"id": created, "name": name}

        super().__init__(handler=_create_project_task, **kwargs)


class HoldedUpdateProjectTask(_HoldedTool):
    name: str = "holded_update_project_task"
    description: str | None = (
        "Change some fields of a task of the current Holded Projects, e.g. mark it done or hand it over, and leave "
        "the rest alone."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_project_task(
            task_id: str = _identifier("task"),
            name: str | None = Field(None, min_length=1, max_length=500),
            description: str | None = Field(None, description="Text or HTML."),
            status: str | None = Field(
                None, description=f"Id of a status {_setting('task_options')}. Those of kind 'done' finish the task."
            ),
            assignee_ids: list[str] | None = Field(
                None, max_length=200, description="All the users in charge. An empty list leaves nobody."
            ),
            priority: str | None = Field(None, description=f"Id of a priority {_setting('task_options')}."),
            start_date: str | None = Field(None, description="YYYY-MM-DD."),
            due_date: str | None = Field(None, description="YYYY-MM-DD."),
            estimated_hours: float | None = Field(None, ge=0, allow_inf_nan=False),
        ) -> Any:
            body = _given(
                name=name,
                description=description,
                status=status,
                assignee_ids=assignee_ids,
                priority=priority,
                start_date=_day("start_date", start_date) if start_date is not None else None,
                due_date=_day("due_date", due_date) if due_date is not None else None,
                estimated_hours=estimated_hours,
            )
            if not body:
                raise ValueError("Nothing to change: give at least one field.")
            what = f"the task {task_id}"
            path = f"projects/tasks/{task_id}"
            await _write(await _key(self), "PATCH", path, what, "projects:projects.write", body)
            return {"id": task_id, "changed": sorted(body)}

        super().__init__(handler=_update_project_task, **kwargs)


# --- Team ---


class HoldedListEmployees(_HoldedReadTool):
    name: str = "holded_list_employees"
    description: str | None = (
        "Look up the employees in Holded by name, email or code: work email and phone, job title, team and manager. "
        "Salaries, bank accounts and identity numbers are never returned."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_employees(
            search: str | None = Field(None, min_length=1, description="Name, surname, email or code."),
            limit: int = _limit(),
            cursor: str | None = _cursor(),
        ) -> Any:
            params = {"search": search, "limit": limit, "cursor": cursor}
            what = "the list of employees"
            return await _page(await _key(self), "employees", what, "team:employees.read", _EMPLOYEE_FIELDS, params)

        super().__init__(handler=_list_employees, **kwargs)


assert set(_DOCUMENTS) == set(get_args(DocumentType))
