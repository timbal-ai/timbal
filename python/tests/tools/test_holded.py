"""Holded tools against a simulated API.

No network: requests stop at httpx's transport. The answers copy the examples of Holded's own OpenAPI document
(https://api.holded.com/openapi/api2.json), they were not recorded from an account.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any, NamedTuple, get_args

import httpx
import pytest
import timbal.tools
from timbal.core.tool import Tool
from timbal.errors import CredentialNotAvailable
from timbal.platform.integrations import Integration
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.tools import holded as hd
from timbal.tools.holded import HoldedError
from timbal.types.file import File

KEY = "madeupkey0123456789abcdef"
ID = "507f1f77bcf86cd799439011"
CONTACT = "5aba2ed5efb8a800121d8541"
PRODUCT = "5f43c1c5efb8a8001a2b3c4d"
OTHER = "5f43c1c5efb8a8001a2b3c4e"
API = "/api/v2"

TOOLS = [
    cls
    for name, cls in sorted(vars(hd).items())
    if isinstance(cls, type) and issubclass(cls, Tool) and name.startswith("Holded")
]
READERS = {cls.__name__ for cls in TOOLS if cls.__name__.startswith(("HoldedGet", "HoldedList"))}
DOCUMENT_TYPES = get_args(hd.DocumentType)

Reply = httpx.Response | Exception


def answer(content: Any, status: int = 200, **headers: str) -> httpx.Response:
    return httpx.Response(status, json=content, headers=headers)


def page(*items: dict[str, Any], cursor: str | None = None) -> httpx.Response:
    return answer({"items": list(items), "cursor": cursor, "has_more": cursor is not None})


def created(record: str = ID) -> httpx.Response:
    return answer({"id": record}, 201)


def problem(status: int, detail: str = "", headers: dict[str, str] | None = None, **more: Any) -> httpx.Response:
    names = {401: "unauthorized", 403: "forbidden", 404: "not-found", 422: "unprocessable-entity"}
    kind = f"https://api.holded.com/problems/{names.get(status, 'problem')}"
    body = {"type": kind, "title": "Problem", "status": status, "detail": detail, **more}
    return httpx.Response(status, json=body, headers=headers)


def line(**changes: Any) -> dict[str, Any]:
    """A line as a document returns it."""
    return {
        "line_id": "1",
        "name": "Web design",
        "description": "",
        "price": "100.12345678",
        "units": "2.00000000",
        "discount": "10.00000000",
        "tax": "21",
        "taxes": ["s_iva_21"],
        "tags": [],
        "product_id": PRODUCT,
        "variant_id": None,
        "service_id": None,
        "sku": "WEB-1",
        "weight": "0.00000000",
        "cost_price": None,
        "account": "70500000",
        "project_id": None,
        "retention": "0.00000000",
        "unit_type": "hours",
        "supplied": False,
    } | changes


def document(**changes: Any) -> dict[str, Any]:
    return {
        "id": ID,
        "document_number": None,
        "contact_id": CONTACT,
        "contact_name": "Acme Corp",
        "description": "Website",
        "date": "2026-01-15",
        "due_date": "2026-02-15",
        "subtotal": "180.22",
        "discount": "0.00",
        "total": "218.07",
        "tax": "37.85",
        "currency": "EUR",
        "currency_change": "1.00",
        "status": "pending",
        "tags": ["web"],
        "lines": [line()],
        "notes": "Call first",
        "language": "es",
        "accounting_date": None,
        "approved_at": None,
        "draft": True,
        "custom_fields": [{"field": "PO", "value": "77"}],
        "warehouse_id": None,
        "shipping": "hidden",
        "shipping_data": None,
        "shipping_address": {"type": "hidden"},
        "payment_method_id": OTHER,
        "body": "<p>Thanks</p>",
        "multiple_due_dates": None,
    } | changes


ISSUED = {"draft": False, "approved_at": "2026-01-15T13:00:00+01:00", "document_number": "F260001"}


class Holded:
    """Answers the requests in order, and keeps them."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Reply] = []
        self.waits: list[float] = []

    def answers(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    @property
    def calls(self) -> list[str]:
        return [f"{request.method} {request.url.path.removeprefix(API)}" for request in self.requests]

    def params(self, index: int = -1) -> dict[str, str]:
        return dict(self.requests[index].url.params)

    def sent(self, index: int = -1) -> dict[str, Any]:
        """The body of a write."""
        return json.loads(self.requests[index].content)


@pytest.fixture
def holded(monkeypatch: pytest.MonkeyPatch) -> Holded:
    simulated = Holded()

    async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
        simulated.requests.append(request)
        assert simulated.replies, f"unexpected request: {request.method} {request.url}"
        reply = simulated.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def sleep(seconds: float) -> None:
        simulated.waits.append(seconds)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(hd.asyncio, "sleep", sleep)
    return simulated


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOLDED_API_KEY", KEY)


async def call(tool: Tool, **arguments: Any) -> Any:
    """Validate the arguments as a model's would be, and run the handler."""
    params = tool.params_model.model_validate(arguments)
    return await tool.handler(**{name: getattr(params, name) for name in type(params).model_fields})


def integration(monkeypatch: pytest.MonkeyPatch, **holds: str) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("holded", "1")


def types_that(action: str) -> list[str]:
    return [name for name in DOCUMENT_TYPES if action in hd._DOCUMENTS[name].actions]


def types_that_do_not(action: str) -> list[str]:
    return [name for name in DOCUMENT_TYPES if action not in hd._DOCUMENTS[name].actions]


# ---------------------------------------------------------------------------
# The set of tools
# ---------------------------------------------------------------------------


class TestTools:
    def test_exported(self) -> None:
        assert len(TOOLS) == 45
        for cls in TOOLS:
            assert cls.__name__ in timbal.tools.__all__
            assert getattr(timbal.tools, cls.__name__) is cls

    def test_only_the_readers_are_read_only(self) -> None:
        assert {cls.__name__ for cls in TOOLS if cls().read_only} == READERS

    def test_names(self) -> None:
        names = [cls().name for cls in TOOLS]
        assert len(set(names)) == len(names)
        assert all(name.startswith("holded_") for name in names)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_key_is_not_an_argument(self, cls: type[Tool]) -> None:
        assert not {"api_key", "integration", "document_types"} & set(cls().params_model.model_fields)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_config_masks_the_key(self, cls: Callable[..., Tool]) -> None:
        tool = cls(api_key=KEY)
        assert KEY not in json.dumps(tool.get_config(), default=str)
        assert KEY not in repr(tool)


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class TestConnection:
    async def test_the_key_goes_in_the_authorization_header_only(self, holded: Holded) -> None:
        holded.answers(answer({"id": CONTACT}))
        await call(hd.HoldedGetContact(), contact_id=CONTACT)
        [request] = holded.requests
        assert request.headers["authorization"] == f"Bearer {KEY}"
        assert str(request.url) == f"https://api.holded.com/api/v2/contacts/{CONTACT}"
        assert "key" not in request.headers  # how API v1 took it

    async def test_amounts_are_asked_with_a_dot(self, holded: Holded) -> None:
        holded.answers(answer(document()))
        await call(hd.HoldedGetDocument(), document_type="invoice", document_id=ID)
        assert holded.requests[0].headers["x-number-format"] == "dot"
        assert "x-decimals" not in holded.requests[0].headers

    async def test_the_field_wins_over_the_integration(self, holded: Holded, monkeypatch: pytest.MonkeyPatch) -> None:
        holded.answers(answer({"id": CONTACT}))
        connection = integration(monkeypatch, api_key="another")
        await call(hd.HoldedGetContact(integration=connection, api_key="fromfield"), contact_id=CONTACT)
        assert holded.requests[0].headers["authorization"] == "Bearer fromfield"

    async def test_the_integration_wins_over_the_environment(
        self, holded: Holded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        holded.answers(answer({"id": CONTACT}))
        await call(hd.HoldedGetContact(integration=integration(monkeypatch, api_key="another")), contact_id=CONTACT)
        assert holded.requests[0].headers["authorization"] == "Bearer another"

    async def test_the_environment_does_not_complete_an_integration(
        self, holded: Holded, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValueError, match="holds no api_key") as caught:
            await call(hd.HoldedGetContact(integration=integration(monkeypatch)), contact_id=CONTACT)
        assert not isinstance(caught.value, CredentialNotAvailable)  # the platform would use another connection
        assert not holded.requests

    async def test_without_any_key(self, holded: Holded, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HOLDED_API_KEY")
        with pytest.raises(CredentialNotAvailable, match="HOLDED_API_KEY"):
            await call(hd.HoldedGetContact(), contact_id=CONTACT)
        assert not holded.requests

    @pytest.mark.parametrize("key", ["made up", "made\nup", "clavé", "made\u200bup"])
    async def test_a_key_pasted_wrong_is_refused_without_repeating_it(self, holded: Holded, key: str) -> None:
        with pytest.raises(ValueError, match="characters no key has") as caught:
            await call(hd.HoldedGetContact(api_key=key), contact_id=CONTACT)
        assert key not in str(caught.value)
        assert not holded.requests

    async def test_a_redirect_is_not_followed(self, holded: Holded) -> None:
        holded.answers(httpx.Response(302, headers={"location": "https://elsewhere.example.com/"}))
        with pytest.raises(HoldedError, match="redirected"):
            await call(hd.HoldedGetContact(), contact_id=CONTACT)
        assert len(holded.requests) == 1

    @pytest.mark.parametrize("record", ["..", "1", f"{ID}/../../x", ID.upper(), f"{ID}?x=1", ""])
    async def test_an_id_cannot_change_the_path(self, holded: Holded, record: str) -> None:
        with pytest.raises(ValueError):
            await call(hd.HoldedGetContact(), contact_id=record)
        assert not holded.requests


# ---------------------------------------------------------------------------
# What goes wrong
# ---------------------------------------------------------------------------


READ = (hd.HoldedGetContact, {"contact_id": CONTACT})
WRITE = (hd.HoldedAddDealNote, {"deal_id": ID, "note": "Called"})


class TestErrors:
    @pytest.mark.parametrize(
        ("reply", "said"),
        [
            (problem(400, "limit must be a number"), "limit must be a number"),
            (problem(401, "Invalid API key"), "refused the key.*Settings > Developers > Credentials.*Invalid API key"),
            (problem(402, "Invoice limit reached"), "plan of the Holded account.*Invoice limit reached"),
            (problem(403, "Missing scope"), "needs the permission contacts:contacts.read.*Missing scope"),
            (problem(404, "Contact not found"), f"has not found the contact {CONTACT}.*Contact not found"),
            (problem(409, "Version conflict"), "HTTP 409.*Version conflict"),
            (problem(422, "Invalid", errors={"code": [{"message": "Bad NIF", "code": "x"}]}), "Invalid; code: Bad NIF"),
            (problem(423, "Locked period"), "HTTP 423.*Locked period"),
            (problem(500, "Oops"), "failed on the request.*HTTP 500.*Oops"),
            (httpx.Response(400, text="<html>nginx</html>"), "HTTP 400.*no reason given"),
        ],
        ids=lambda value: str(value.status_code) if isinstance(value, httpx.Response) else "",
    )
    async def test_says_what_happened(self, holded: Holded, reply: httpx.Response, said: str) -> None:
        holded.answers(reply)
        with pytest.raises(HoldedError, match=said) as caught:
            await call(READ[0](), **READ[1])
        assert caught.value.status == reply.status_code
        assert len(holded.requests) == 1

    async def test_a_long_reason_is_cut(self, holded: Holded) -> None:
        holded.answers(problem(400, "x" * 50_000))
        with pytest.raises(HoldedError) as caught:
            await call(READ[0](), **READ[1])
        assert len(str(caught.value)) < 1_100

    async def test_the_limit_per_minute_is_waited_for(self, holded: Holded) -> None:
        holded.answers(problem(429, headers={"Retry-After": "7", "X-RateLimit-Window": "minute"}), answer({"id": "x"}))
        assert await call(READ[0](), **READ[1]) == {"id": "x"}
        assert holded.waits == [7]

    async def test_a_long_wait_is_left_to_the_caller(self, holded: Holded) -> None:
        holded.answers(problem(429, headers={"Retry-After": "60", "X-RateLimit-Window": "minute"}))
        with pytest.raises(HoldedError, match="Try again in 60 seconds"):
            await call(READ[0](), **READ[1])
        assert holded.waits == []

    @pytest.mark.parametrize(
        "headers",
        [
            {"X-RateLimit-Window": "month", "Retry-After": "864000"},
            {"X-Api-Usage": "500", "X-Api-Usage-Remaining": "0", "Retry-After": "864000"},
        ],
        ids=["window", "usage"],
    )
    async def test_the_monthly_quota_is_told_apart(self, holded: Holded, headers: dict[str, str]) -> None:
        holded.answers(problem(429, headers=headers))
        with pytest.raises(HoldedError, match=r"this month.*renews in 10\.0 days"):
            await call(READ[0](), **READ[1])
        assert holded.waits == []

    async def test_a_spent_quota_is_not_tried_again(self, holded: Holded) -> None:
        holded.answers(problem(429, headers={"X-Api-Usage-Remaining": "0"}))
        with pytest.raises(HoldedError, match=r"this month\.$"):
            await call(READ[0](), **READ[1])
        assert holded.waits == []

    async def test_a_limit_without_a_wait_is_tried_again(self, holded: Holded) -> None:
        holded.answers(problem(429), problem(429), answer({"id": "x"}))
        assert await call(READ[0](), **READ[1]) == {"id": "x"}
        assert holded.waits == [1, 2]

    @pytest.mark.parametrize("status", [502, 503, 504])
    async def test_a_read_is_tried_again(self, holded: Holded, status: int) -> None:
        holded.answers(problem(status), httpx.ConnectError("down"), answer({"id": "x"}))
        assert await call(READ[0](), **READ[1]) == {"id": "x"}
        assert holded.waits == [1, 2]

    async def test_a_read_is_not_tried_forever(self, holded: Holded) -> None:
        holded.answers(*[problem(503, "Down")] * 3)
        with pytest.raises(HoldedError, match="HTTP 503"):
            await call(READ[0](), **READ[1])
        assert len(holded.requests) == 3

    @pytest.mark.parametrize(
        "reply",
        [
            problem(429, headers={"Retry-After": "1"}),
            problem(503),
            httpx.ReadTimeout("slow"),
            httpx.RemoteProtocolError("cut"),
            httpx.ConnectError("down"),
        ],
        ids=["429", "503", "timeout", "cut", "unreachable"],
    )
    async def test_a_write_is_never_tried_again(self, holded: Holded, reply: Reply) -> None:
        holded.answers(reply)
        with pytest.raises(HoldedError):
            await call(WRITE[0](), **WRITE[1])
        assert len(holded.requests) == 1

    @pytest.mark.parametrize(
        ("reply", "maybe_made"),
        [
            (httpx.ReadTimeout("slow"), True),
            (httpx.WriteError("cut"), True),
            (httpx.RemoteProtocolError("cut"), True),
            (problem(500), True),
            (httpx.Response(200, text="<html>"), True),
            (httpx.ConnectError("down"), False),
            (httpx.ConnectTimeout("down"), False),
            (problem(422, "No"), False),
        ],
        ids=["timeout", "write", "cut", "500", "not-json", "unreachable", "connect-timeout", "422"],
    )
    async def test_a_write_says_whether_it_may_have_been_made(
        self, holded: Holded, reply: Reply, maybe_made: bool
    ) -> None:
        holded.answers(reply)
        with pytest.raises(HoldedError) as caught:
            await call(WRITE[0](), **WRITE[1])
        assert ("may have been made" in str(caught.value)) is maybe_made

    @pytest.mark.parametrize("reply", [httpx.Response(200, text="<html>"), answer([]), answer(None)])
    async def test_a_read_answered_by_something_else(self, holded: Holded, reply: httpx.Response) -> None:
        holded.answers(reply)
        with pytest.raises(HoldedError, match="is not Holded's API"):
            await call(READ[0](), **READ[1])

    async def test_a_list_without_items(self, holded: Holded) -> None:
        holded.answers(answer({"status": "ok"}))
        with pytest.raises(HoldedError, match="is not Holded's API"):
            await call(hd.HoldedListProducts())

    @pytest.mark.parametrize("reply", [answer({}, 201), answer({"id": "../x"}, 201), httpx.Response(201)])
    async def test_a_new_record_without_an_id(self, holded: Holded, reply: httpx.Response) -> None:
        holded.answers(reply)
        with pytest.raises(HoldedError, match="may have been created"):
            await call(WRITE[0](), **WRITE[1])


class TestTheKeyStaysOut:
    """Whole runs, as an agent makes them: what is stored, logged and shown."""

    @pytest.mark.parametrize(
        "reply",
        [
            answer({"id": CONTACT, "name": "Acme"}),
            problem(401, f"Invalid key {KEY}"),
            problem(422, "Invalid", errors={"key": [{"message": f"Bearer {KEY}"}]}),
            httpx.Response(302, headers={"location": f"https://example.com/?key={KEY}"}),
            httpx.ReadTimeout(f"failed with {KEY}"),
        ],
        ids=["success", "refused", "fields", "redirect", "timeout"],
    )
    async def test_run(
        self, holded: Holded, reply: Reply, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
    ) -> None:
        caplog.set_level(logging.DEBUG)
        provider = InMemoryTracingProvider.configured(_storage={})
        holded.answers(reply)
        output = await hd.HoldedGetContact(api_key=KEY, tracing_provider=provider)(contact_id=CONTACT).collect()
        assert len(holded.requests) == 1
        [trace] = provider._storage.values()
        [span] = trace.values()
        out, err = capfd.readouterr()
        for shown in (output.model_dump_json(), json.dumps(span.model_dump(), default=str), caplog.text, out, err):
            assert KEY not in shown


# ---------------------------------------------------------------------------
# Reading documents
# ---------------------------------------------------------------------------


PATHS = {
    "invoice": "/invoices",
    "sales_receipt": "/sales-receipts",
    "credit_note": "/credit-notes",
    "receipt_note": "/receipt-notes",
    "estimate": "/estimates",
    "proforma": "/proformas",
    "sales_order": "/sales-orders",
    "waybill": "/waybills",
    "purchase": "/purchases",
    "purchase_order": "/purchase-orders",
    "purchase_receipt": "/purchase-receipts",
    "purchase_shipment": "/purchase-shipments",
    "purchase_refund": "/purchase-refunds",
}
ONE = PATHS | {"purchase_refund": "/purchases/refund"}
SCOPES = {
    "invoice": "sales:invoices",
    "sales_receipt": "sales:receipts",
    "credit_note": "sales:invoices",
    "receipt_note": "sales:invoices",
    "estimate": "sales:estimates",
    "proforma": "sales:proforms",
    "sales_order": "inventory:sales-orders",
    "waybill": "inventory:shipments",
    "purchase": "accounting:purchases",
    "purchase_order": "inventory:purchase-orders",
    "purchase_receipt": "accounting:purchases",
    "purchase_shipment": "inventory:purchase-shipments",
    "purchase_refund": "accounting:purchases",
}


class TestListDocuments:
    @pytest.mark.parametrize("document_type", DOCUMENT_TYPES)
    async def test_each_type(self, holded: Holded, document_type: str) -> None:
        holded.answers(page())
        await call(hd.HoldedListDocuments(), document_type=document_type)
        assert holded.calls == [f"GET {PATHS[document_type]}"]
        order = {} if document_type == "purchase_refund" else {"sort": "-date"}
        assert holded.params() == {"limit": "20"} | order

    @pytest.mark.parametrize("document_type", DOCUMENT_TYPES)
    async def test_a_refusal_names_the_permission(self, holded: Holded, document_type: str) -> None:
        holded.answers(problem(403))
        with pytest.raises(HoldedError, match=f"permission {SCOPES[document_type]}.read,"):
            await call(hd.HoldedListDocuments(), document_type=document_type)

    async def test_filters(self, holded: Holded) -> None:
        holded.answers(page())
        await call(
            hd.HoldedListDocuments(),
            document_type="invoice",
            contact_id=CONTACT,
            status="outstanding",
            approval_status="approved",
            start_date="2026-01-01",
            end_date="2026-01-31",
            due_from="2026-02-01",
            due_to="2026-02-28",
            sort="-due_date",
            limit=50,
            cursor="abc",
        )
        assert holded.params() == {
            "contact_id": CONTACT,
            "status": "outstanding",
            "approval_status": "approved",
            "start_date": "2026-01-01",
            "end_date": "2026-01-31",
            "due_date_start": "2026-02-01",
            "due_date_end": "2026-02-28",
            "sort": "-dueDate",
            "limit": "50",
            "cursor": "abc",
        }

    async def test_the_answer(self, holded: Holded) -> None:
        holded.answers(page(document(payments_total="10.00", payments_pending="208.07"), cursor="next"))
        result = await call(hd.HoldedListDocuments(), document_type="invoice")
        [found] = result.pop("items")
        assert result == {"count": 1, "has_more": True, "next_cursor": "next"}
        assert found["total"] == "218.07"
        assert found["payments_pending"] == "208.07"
        assert "lines" not in found

    async def test_the_last_page_has_no_cursor(self, holded: Holded) -> None:
        holded.answers(answer({"items": [], "cursor": "leftover", "has_more": False}))
        result = await call(hd.HoldedListDocuments(), document_type="invoice")
        assert result["next_cursor"] is None

    async def test_by_number(self, holded: Holded) -> None:
        holded.answers(page())
        await call(hd.HoldedListDocuments(), document_type="invoice", number="F260", cursor="abc")
        assert holded.calls == ["GET /invoices/find-by-number"]
        assert holded.params() == {"document_number": "F260", "limit": "20", "cursor": "abc"}

    @pytest.mark.parametrize(
        ("arguments", "said"),
        [
            ({"document_type": "estimate", "number": "E1"}, "number finds invoices"),
            ({"document_type": "invoice", "number": "F1", "status": "pending"}, "number finds invoices"),
            ({"document_type": "waybill", "approval_status": "draft"}, "no approval_status for a waybill"),
            ({"document_type": "estimate", "due_from": "2026-01-01"}, "no due_from and due_to for a estimate"),
            ({"document_type": "estimate", "status": "outstanding"}, "no status 'outstanding'"),
            ({"document_type": "purchase_receipt", "sort": "due_date"}, "no sorting by due date"),
            ({"document_type": "purchase_refund", "sort": "total"}, "no sorting for a purchase_refund"),
            ({"document_type": "invoice", "start_date": "01/02/2026"}, "start_date is '01/02/2026'.*YYYY-MM-DD"),
            (
                {"document_type": "invoice", "start_date": "2026-02-01", "end_date": "2026-01-01"},
                "wrong way round",
            ),
            ({"document_type": "invoice", "limit": 0}, "limit"),
            ({"document_type": "invoice", "limit": 101}, "limit"),
            ({"document_type": "bill"}, "document_type"),
        ],
    )
    async def test_refused_before_asking(self, holded: Holded, arguments: dict[str, Any], said: str) -> None:
        with pytest.raises(ValueError, match=said):
            await call(hd.HoldedListDocuments(), **arguments)
        assert not holded.requests


class TestGetDocument:
    @pytest.mark.parametrize("document_type", DOCUMENT_TYPES)
    async def test_each_type(self, holded: Holded, document_type: str) -> None:
        holded.answers(answer(document()))
        result = await call(hd.HoldedGetDocument(), document_type=document_type, document_id=ID)
        assert holded.calls == [f"GET {ONE[document_type]}/{ID}"]
        assert result["lines"] == [line()]
        assert result["draft"] is True
        assert "shipping_data" not in result

    @pytest.mark.parametrize("document_type", types_that("pdf"))
    async def test_pdf(self, holded: Holded, document_type: str) -> None:
        content = b"%PDF-1.7 made up"
        holded.answers(httpx.Response(200, content=content, headers={"content-type": "application/pdf"}))
        result = await call(hd.HoldedGetDocumentPdf(), document_type=document_type, document_id=ID)
        assert holded.calls == [f"GET {ONE[document_type]}/{ID}/pdf"]
        assert isinstance(result, File)
        assert result.name == f"{document_type}-{ID}.pdf"
        assert result.read() == content

    async def test_something_that_is_not_a_pdf(self, holded: Holded) -> None:
        holded.answers(httpx.Response(200, text="<html>"))
        with pytest.raises(HoldedError, match="the PDF of the invoice .* came back as something else"):
            await call(hd.HoldedGetDocumentPdf(), document_type="invoice", document_id=ID)

    async def test_the_pdf_survives_a_whole_run(self, holded: Holded) -> None:
        holded.answers(httpx.Response(200, content=b"%PDF-1.7 made up"))
        output = await hd.HoldedGetDocumentPdf()(document_type="invoice", document_id=ID).collect()
        assert output.status.code == "success"
        assert isinstance(output.output, File)


class TestWhatEachTypeAllows:
    """The actions Holded has no endpoint for are refused before asking."""

    def test_the_table(self) -> None:
        assert set(types_that("approve")) == set(DOCUMENT_TYPES) - {"purchase_receipt", "purchase_refund"}
        sent = {"invoice", "sales_receipt", "credit_note", "receipt_note", "estimate", "proforma", "sales_order"}
        assert set(types_that("send")) == set(types_that("pdf")) == sent | {"waybill", "purchase_order"}
        paid = {"invoice", "sales_receipt", "credit_note", "receipt_note", "purchase"}
        assert set(types_that("pay")) == paid
        assert types_that("cancel") == ["invoice", "sales_order"]
        assert types_that_do_not("delete") == ["purchase_refund"]
        fiscal = {name for name, found in hd._DOCUMENTS.items() if found.fiscal}
        assert fiscal == {"invoice", "sales_receipt", "credit_note", "receipt_note"}

    @pytest.mark.parametrize(
        ("cls", "action", "more"),
        [
            (hd.HoldedApproveDocument, "approve", {}),
            (hd.HoldedSendDocument, "send", {}),
            (hd.HoldedGetDocumentPdf, "pdf", {}),
            (hd.HoldedRecordPayment, "pay", {"amount": 1, "date": "2026-01-01"}),
            (hd.HoldedDeleteDocument, "delete", {}),
        ],
        ids=["approve", "send", "pdf", "pay", "delete"],
    )
    async def test_refused(self, holded: Holded, cls: Callable[..., Tool], action: str, more: dict[str, Any]) -> None:
        for document_type in types_that_do_not(action):
            with pytest.raises(ValueError, match=f"{document_type}. It does: "):
                await call(cls(), document_type=document_type, document_id=ID, **more)
        assert not holded.requests

    async def test_a_tool_limited_to_some_types(self, holded: Holded) -> None:
        holded.answers(page())
        limited: dict[str, Any] = {"document_types": ["estimate", "sales_order"]}
        await call(hd.HoldedListDocuments(**limited), document_type="estimate")
        for tool, arguments in (
            (hd.HoldedListDocuments(**limited), {"document_type": "invoice"}),
            (hd.HoldedApproveDocument(**limited), {"document_type": "invoice", "document_id": ID}),
            (
                hd.HoldedConvertDocument(**limited),
                {"source_type": "estimate", "source_id": ID, "target_type": "invoice"},
            ),
        ):
            with pytest.raises(ValueError, match="only works on estimate, sales_order"):
                await call(tool, **arguments)
        assert len(holded.requests) == 1


# ---------------------------------------------------------------------------
# Creating documents
# ---------------------------------------------------------------------------


NEW = {"document_type": "invoice", "date": "2026-01-15", "contact_id": CONTACT}
DESIGN = {"name": "Web design", "price": 100}


class TestCreateDocument:
    async def test_the_whole_request(self, holded: Holded) -> None:
        holded.answers(created(), answer(document()))
        result = await call(
            hd.HoldedCreateDocument(),
            **NEW,
            due_date="2026-02-15",
            description="Website",
            notes="Call first",
            body="Thanks",
            discount_percent=5,
            payment_method_id=OTHER,
            numbering_series_id=OTHER,
            warehouse_id=OTHER,
            sales_channel_id=OTHER,
            currency="USD",
            exchange_rate=1.25,
            language="es",
            tags=["web"],
            lines=[
                {"name": "Phase 1", "kind": "title"},
                {
                    "name": "Web design",
                    "units": 1.5,
                    "price": 0.1,
                    "discount_percent": 10,
                    "taxes": ["s_iva_21"],
                    "retention_percent": 15,
                    "description": "Home page",
                    "product_id": PRODUCT,
                    "variant_id": OTHER,
                    "sku": "WEB-1",
                    "account": OTHER,
                    "project_id": OTHER,
                    "unit_type": "hours",
                    "supplied": False,
                },
            ],
        )
        assert holded.calls == ["POST /invoices", f"GET /invoices/{ID}"]
        assert holded.sent(0) == {
            "contact_id": CONTACT,
            "date": "2026-01-15",
            "due_date": "2026-02-15",
            "description": "Website",
            "notes": "Call first",
            "body": "Thanks",
            "discount": 5,
            "payment_method_id": OTHER,
            "number_line_id": OTHER,
            "warehouse_id": OTHER,
            "sales_channel_id": OTHER,
            "currency": "USD",
            "currency_change": 1.25,
            "language": "es",
            "tags": ["web"],
            "default_taxes": False,
            "items": [
                {"name": "Phase 1", "type": "title"},
                {
                    "name": "Web design",
                    "units": 1.5,
                    "price": "0.1",
                    "discount": 10,
                    "taxes": ["s_iva_21"],
                    "retention": 15,
                    "description": "Home page",
                    "product_id": PRODUCT,
                    "variant_id": OTHER,
                    "sku": "WEB-1",
                    "account": OTHER,
                    "project_id": OTHER,
                    "unit_type": "hours",
                    "supplied": False,
                },
            ],
        }
        assert result == {
            "document_type": "invoice",
            "id": ID,
            "document_number": None,
            "draft": True,
            "approved_at": None,
            "contact_name": "Acme Corp",
            "date": "2026-01-15",
            "due_date": "2026-02-15",
            "subtotal": "180.22",
            "tax": "37.85",
            "total": "218.07",
            "currency": "EUR",
            "status": "pending",
        }

    @pytest.mark.parametrize("document_type", DOCUMENT_TYPES)
    async def test_each_type_is_only_created(self, holded: Holded, document_type: str) -> None:
        holded.answers(created(), answer(document()))
        await call(hd.HoldedCreateDocument(), **NEW | {"document_type": document_type}, lines=[DESIGN])
        assert holded.calls == [f"POST {ONE[document_type]}", f"GET {ONE[document_type]}/{ID}"]

    async def test_an_account_that_approves_on_saving(self, holded: Holded) -> None:
        holded.answers(created(), answer(document(**ISSUED)))
        result = await call(hd.HoldedCreateDocument(), **NEW, lines=[DESIGN])
        assert result["document_number"] == "F260001"
        assert "already issued" in result["note"]

    async def test_created_but_not_read_back(self, holded: Holded) -> None:
        holded.answers(created(), problem(403, "Missing scope"))
        result = await call(hd.HoldedCreateDocument(), **NEW, lines=[DESIGN])
        assert result["id"] == ID
        assert "It was created, but it could not be read" in result["note"]

    async def test_the_number_of_the_supplier(self, holded: Holded) -> None:
        holded.answers(created(), answer(document()))
        await call(
            hd.HoldedCreateDocument(), **NEW | {"document_type": "purchase"}, lines=[DESIGN], supplier_number="A-9"
        )
        assert holded.sent(0)["number"] == "A-9"

    async def test_a_receipt_without_contact(self, holded: Holded) -> None:
        holded.answers(created(), answer(document()))
        await call(hd.HoldedCreateDocument(), document_type="sales_receipt", date="2026-01-15", lines=[DESIGN])
        assert "contact_id" not in holded.sent(0)

    @pytest.mark.parametrize(
        ("lines", "asks"),
        [
            ([DESIGN], True),
            ([DESIGN | {"taxes": []}], False),
            ([DESIGN | {"taxes": ["s_iva_21"]}], False),
            ([DESIGN, DESIGN | {"taxes": ["s_iva_21"]}], True),
            ([{"name": "Phase", "kind": "title"}, DESIGN | {"taxes": []}], False),
        ],
        ids=["unsaid", "none", "said", "mixed", "title"],
    )
    async def test_default_taxes_only_where_nothing_was_said(
        self, holded: Holded, lines: list[dict[str, Any]], asks: bool
    ) -> None:
        holded.answers(created(), answer(document()))
        await call(hd.HoldedCreateDocument(), **NEW, lines=lines)
        assert holded.sent(0)["default_taxes"] is asks
        for given, sent in zip(lines, holded.sent(0)["items"], strict=True):
            assert given.get("taxes") == sent.get("taxes")

    @pytest.mark.parametrize(
        ("price", "sent"),
        [(100, "100"), (0.1, "0.1"), (12.5, "12.5"), (1e-7, "0.0000001"), (1e6, "1000000"), (-5, "-5")],
    )
    async def test_prices_are_plain_text(self, holded: Holded, price: float, sent: str) -> None:
        holded.answers(created(), answer(document()))
        await call(hd.HoldedCreateDocument(), **NEW, lines=[DESIGN | {"price": price}])
        assert holded.sent(0)["items"][0]["price"] == sent

    @pytest.mark.parametrize(
        ("changes", "said"),
        [
            ({"contact_id": None}, "invoice needs a contact_id"),
            ({"date": "15-01-2026"}, "date is '15-01-2026'"),
            ({"date": "2026-02-30"}, "not a day"),
            ({"due_date": "soon"}, "due_date is 'soon'"),
            ({"lines": []}, "lines"),
            ({"lines": [{"name": "Phase", "kind": "title"}]}, "at least one line"),
            ({"lines": [{"name": "Web design"}]}, "'Web design' has no price"),
            ({"lines": [DESIGN | {"variant_id": OTHER}]}, "without its product_id"),
            ({"lines": [DESIGN | {"product_id": PRODUCT}]}, "catalog product.*Give its taxes"),
            ({"lines": [DESIGN | {"service_id": PRODUCT}]}, "catalog product.*Give its taxes"),
            ({"lines": [DESIGN, DESIGN | {"taxes": []}]}, "Give taxes on every line"),
            ({"lines": [DESIGN | {"quantity": 3}]}, "quantity"),
            ({"lines": [DESIGN | {"price": float("nan")}]}, "price"),
            ({"lines": [DESIGN | {"discount_percent": 101}]}, "discount_percent"),
            ({"supplier_number": "F1"}, "does not take supplier_number on a invoice"),
            ({"document_type": "waybill", "body": "x"}, "does not take body on a waybill"),
            ({"document_type": "purchase", "sales_channel_id": OTHER}, "does not take sales_channel_id"),
            (
                {"document_type": "estimate", "lines": [DESIGN | {"retention_percent": 15}]},
                "has retention_percent.*one more key in taxes",
            ),
            ({"exchange_rate": 1.1}, "needs a currency"),
            ({"currency": "euro"}, "currency"),
        ],
    )
    async def test_refused_before_asking(self, holded: Holded, changes: dict[str, Any], said: str) -> None:
        with pytest.raises(ValueError, match=said):
            await call(hd.HoldedCreateDocument(), **{**NEW, "lines": [DESIGN], **changes})
        assert not holded.requests


class TestConvertDocument:
    async def test_makes_a_draft(self, holded: Holded) -> None:
        holded.answers(created(OTHER), answer(document(id=OTHER)))
        result = await call(
            hd.HoldedConvertDocument(),
            source_type="estimate",
            source_id=ID,
            target_type="invoice",
            date="2026-01-20",
            due_date="2026-02-20",
            description="d",
            notes="n",
            numbering_series_id=PRODUCT,
        )
        assert holded.calls == ["POST /documents/convert", f"GET /invoices/{OTHER}"]
        assert holded.sent(0) == {
            "source_type": "estimate",
            "source_id": ID,
            "target_type": "invoice",
            "draft": True,
            "date": "2026-01-20",
            "due_date": "2026-02-20",
            "description": "d",
            "notes": "n",
            "number_line_id": PRODUCT,
        }
        assert result["document_type"] == "invoice"
        assert result["id"] == OTHER

    async def test_names_of_the_types(self, holded: Holded) -> None:
        names = {
            "invoice": "invoice",
            "sales_receipt": "salesreceipt",
            "credit_note": "creditnote",
            "estimate": "estimate",
            "proforma": "proform",
            "sales_order": "salesorder",
            "waybill": "waybill",
            "purchase": "purchase",
            "purchase_order": "order",
        }
        assert set(names) == set(get_args(hd.ConvertibleType))
        for ours, theirs in names.items():
            holded.answers(created(), answer(document()))
            await call(hd.HoldedConvertDocument(), source_type=ours, source_id=ID, target_type=ours)
            assert (holded.sent(-2)["source_type"], holded.sent(-2)["target_type"]) == (theirs, theirs)

    async def test_an_unsupported_pair(self, holded: Holded) -> None:
        holded.answers(problem(422, "Cannot convert waybill to purchase"))
        with pytest.raises(HoldedError, match="Cannot convert waybill to purchase"):
            await call(hd.HoldedConvertDocument(), source_type="waybill", source_id=ID, target_type="purchase")


# ---------------------------------------------------------------------------
# Changing documents
# ---------------------------------------------------------------------------


class TestUpdateDocument:
    async def test_an_invoice_keeps_the_rest(self, holded: Holded) -> None:
        """PUT resets what it does not get, so everything Holded returned goes back with full precision."""
        after = document(due_date="2026-03-01")
        holded.answers(answer(document(total="218.06898886")), answer({"id": ID}), answer(after))
        result = await call(hd.HoldedUpdateDocument(), document_type="invoice", document_id=ID, due_date="2026-03-01")
        assert holded.calls == [f"GET /invoices/{ID}", f"PUT /invoices/{ID}", f"GET /invoices/{ID}"]
        assert holded.requests[0].headers["x-decimals"] == "8"
        assert holded.sent(1) == {
            "contact_id": CONTACT,
            "contact_name": "Acme Corp",
            "description": "Website",
            "date": "2026-01-15",
            "due_date": "2026-03-01",
            "notes": "Call first",
            "body": "<p>Thanks</p>",
            "language": "es",
            "currency": "EUR",
            "tags": ["web"],
            "custom_fields": [{"field": "PO", "value": "77"}],
            "payment_method_id": OTHER,
            "items": [
                {
                    "name": "Web design",
                    "description": "",
                    "price": "100.12345678",
                    "units": 2,
                    "discount": 10,
                    "taxes": ["s_iva_21"],
                    "tags": [],
                    "product_id": PRODUCT,
                    "sku": "WEB-1",
                    "weight": 0,
                    "account": "70500000",
                    "retention": 0,
                    "unit_type": "hours",
                    "supplied": False,
                }
            ],
        }
        assert result["due_date"] == "2026-03-01"
        assert result["also_changed"] == []
        lost = " ".join(result["may_be_reset"])
        assert all(name in lost for name in ("design_id", "numbering_series_id", "sales_channel_id"))
        assert "titles" not in lost

    async def test_an_issued_document_is_not_touched(self, holded: Holded) -> None:
        for document_type in ("invoice", "sales_receipt", "credit_note", "receipt_note"):
            for issued in (ISSUED, {"draft": None, "document_number": "F260001"}, {"draft": False}):
                holded.answers(answer(document(**issued)))
                with pytest.raises(ValueError, match="is issued and is not edited.*credit note"):
                    await call(
                        hd.HoldedUpdateDocument(), document_type=document_type, document_id=ID, date="2026-03-01"
                    )
        assert {request.method for request in holded.requests} == {"GET"}

    async def test_an_approved_estimate_can_change(self, holded: Holded) -> None:
        stored = document(**ISSUED)
        holded.answers(answer(stored), answer({"id": ID}), answer(stored))
        result = await call(hd.HoldedUpdateDocument(), document_type="estimate", document_id=ID, date="2026-03-01")
        sent = holded.sent(1)
        assert set(sent) == {"date", "due_date", "items"} | {"body"}
        assert set(sent["items"][0]) <= hd._LINE_FIELDS
        assert "tax_included" in " ".join(result["may_be_reset"])

    async def test_new_lines_replace_the_old_ones(self, holded: Holded) -> None:
        holded.answers(answer(document()), answer({"id": ID}), answer(document(lines=[], total="50.00")))
        result = await call(
            hd.HoldedUpdateDocument(),
            document_type="invoice",
            document_id=ID,
            lines=[{"name": "Hosting", "price": 50, "taxes": []}],
        )
        assert holded.sent(1)["items"] == [{"name": "Hosting", "units": 1, "price": "50", "taxes": []}]
        assert result["also_changed"] == []

    async def test_a_new_contact_does_not_keep_the_old_name(self, holded: Holded) -> None:
        holded.answers(
            answer(document()),
            answer({"id": ID}),
            answer(document(contact_id=OTHER, contact_name="Beta", language="en")),
        )
        result = await call(hd.HoldedUpdateDocument(), document_type="invoice", document_id=ID, contact_id=OTHER)
        assert holded.sent(1)["contact_id"] == OTHER
        assert "contact_name" not in holded.sent(1)
        assert result["also_changed"] == []

    @pytest.mark.parametrize(
        ("after", "moved"),
        [
            ({"total": "200.00"}, ["total"]),
            ({"total": "218.08"}, ["total"]),
            ({"notes": None}, ["notes"]),
            ({"notes": ""}, ["notes"]),
            ({"lines": [line(account=None)]}, ["lines"]),
            ({"lines": [line(price="100.12", units="2.00")]}, []),
            ({"multiple_due_dates": [{"date": "2026-02-01", "amount": "218.07"}]}, ["multiple_due_dates"]),
        ],
        ids=["total", "cent", "cleared", "emptied", "account", "fewer decimals", "schedule"],
    )
    async def test_says_what_moved_without_being_asked(
        self, holded: Holded, after: dict[str, Any], moved: list[str]
    ) -> None:
        holded.answers(answer(document(total="218.06898886")), answer({"id": ID}), answer(document(**after)))
        result = await call(hd.HoldedUpdateDocument(), document_type="invoice", document_id=ID, tags=["web", "x"])
        assert result["also_changed"] == moved
        assert result["id"] == ID

    async def test_a_discount_that_cannot_be_kept(self, holded: Holded) -> None:
        holded.answers(answer(document(discount="18.02000000")))
        with pytest.raises(ValueError, match=r"remove the discount of 18\.02.*give discount_percent"):
            await call(hd.HoldedUpdateDocument(), document_type="invoice", document_id=ID, notes="x")
        assert len(holded.requests) == 1
        holded.answers(answer(document(discount="18.02")), answer({"id": ID}), answer(document()))
        await call(hd.HoldedUpdateDocument(), document_type="invoice", document_id=ID, notes="x", discount_percent=10)
        assert holded.sent(-2)["discount"] == 10

    async def test_a_withholding_that_cannot_be_kept(self, holded: Holded) -> None:
        holded.answers(answer(document(lines=[line(retention="15.00000000")])))
        with pytest.raises(ValueError, match="lose the 15% withheld on the line 'Web design'"):
            await call(hd.HoldedUpdateDocument(), document_type="purchase", document_id=ID, date="2026-03-01")
        assert len(holded.requests) == 1

    async def test_an_exchange_rate_goes_back(self, holded: Holded) -> None:
        stored = document(currency="USD", currency_change="1.25000000")
        holded.answers(answer(stored), answer({"id": ID}), answer(stored))
        await call(hd.HoldedUpdateDocument(), document_type="invoice", document_id=ID, notes="x")
        assert holded.sent(1)["currency_change"] == 1.25

    async def test_the_number_of_a_purchase_goes_back(self, holded: Holded) -> None:
        stored = document(document_number="A-9", number_line_id=OTHER, deduction_date="2026-01-31")
        holded.answers(answer(stored), answer({"id": ID}), answer(stored))
        await call(hd.HoldedUpdateDocument(), document_type="purchase", document_id=ID, due_date="2026-03-01")
        sent = holded.sent(1)
        assert (sent["number"], sent["number_line_id"], sent["deduction_date"]) == ("A-9", OTHER, "2026-01-31")

    async def test_a_line_that_may_be_a_title(self, holded: Holded) -> None:
        stored = document(lines=[line(name="Phase 1", price="0.00000000", units="1.00000000"), line()])
        holded.answers(answer(stored), answer({"id": ID}), answer(stored))
        result = await call(hd.HoldedUpdateDocument(), document_type="invoice", document_id=ID, notes="x")
        assert "which lines are titles" in result["may_be_reset"]

    @pytest.mark.parametrize("document_type", ["purchase_receipt", "purchase_shipment"])
    async def test_types_that_keep_what_is_left_out(self, holded: Holded, document_type: str) -> None:
        holded.answers(answer({"id": ID}), answer(document(date="2026-03-01")))
        result = await call(hd.HoldedUpdateDocument(), document_type=document_type, document_id=ID, date="2026-03-01")
        assert holded.calls == [f"PUT {ONE[document_type]}/{ID}", f"GET {ONE[document_type]}/{ID}"]
        assert holded.sent(0) == {"date": "2026-03-01"}
        assert result["date"] == "2026-03-01"

    async def test_changed_but_not_read_back(self, holded: Holded) -> None:
        holded.answers(answer(document()), answer({"id": ID}), problem(500))
        result = await call(hd.HoldedUpdateDocument(), document_type="invoice", document_id=ID, notes="x")
        assert "It was updated, but" in result["note"]

    @pytest.mark.parametrize(
        ("arguments", "said"),
        [
            ({"document_type": "invoice"}, "Nothing to change"),
            ({"document_type": "purchase_refund", "date": "2026-01-01"}, "does not update a purchase_refund"),
            ({"document_type": "credit_note", "notes": "x"}, "does not change notes on a credit_note"),
            ({"document_type": "invoice", "supplier_number": "1"}, "does not change supplier_number"),
            ({"document_type": "invoice", "tax_included": True}, "does not change tax_included"),
            ({"document_type": "invoice", "lines": [DESIGN]}, "Give the taxes of the line 'Web design'"),
            ({"document_type": "invoice", "lines": []}, "lines"),
        ],
    )
    async def test_refused_before_asking(self, holded: Holded, arguments: dict[str, Any], said: str) -> None:
        with pytest.raises(ValueError, match=said):
            await call(hd.HoldedUpdateDocument(), document_id=ID, **arguments)
        assert not holded.requests


class TestApproveDocument:
    @pytest.mark.parametrize("document_type", types_that("approve"))
    async def test_each_type(self, holded: Holded, document_type: str) -> None:
        holded.answers(answer(document()), httpx.Response(200), answer(document(**ISSUED)))
        result = await call(hd.HoldedApproveDocument(), document_type=document_type, document_id=ID)
        path = f"{ONE[document_type]}/{ID}"
        assert holded.calls == [f"GET {path}", f"POST {path}/approve", f"GET {path}"]
        assert holded.requests[1].content == b""
        assert result["changed"] is True
        assert result["document_number"] == "F260001"

    async def test_twice(self, holded: Holded) -> None:
        holded.answers(answer(document(**ISSUED)))
        result = await call(hd.HoldedApproveDocument(), document_type="invoice", document_id=ID)
        assert result["changed"] is False
        assert holded.calls == [f"GET /invoices/{ID}"]

    async def test_a_number_alone_is_not_an_approval(self, holded: Holded) -> None:
        holded.answers(answer(document(draft=None, document_number="W1")), httpx.Response(200), answer(document()))
        result = await call(hd.HoldedApproveDocument(), document_type="waybill", document_id=ID)
        assert result["changed"] is True

    async def test_approved_but_not_read_back(self, holded: Holded) -> None:
        holded.answers(answer(document()), httpx.Response(200), problem(500))
        result = await call(hd.HoldedApproveDocument(), document_type="invoice", document_id=ID)
        assert result["changed"] is True
        assert "It was approved, but" in result["note"]


class TestSendDocument:
    async def test_the_request(self, holded: Holded) -> None:
        holded.answers(answer(document(**ISSUED)), httpx.Response(200))
        result = await call(
            hd.HoldedSendDocument(),
            document_type="invoice",
            document_id=ID,
            emails=["ana@example.com"],
            subject="Invoice",
            message="Hello",
            cc=["cc@example.com"],
            bcc=["bcc@example.com"],
        )
        assert holded.calls == [f"GET /invoices/{ID}", f"POST /invoices/{ID}/send"]
        assert holded.sent() == {
            "emails": ["ana@example.com"],
            "subject": "Invoice",
            "message": "Hello",
            "cc": ["cc@example.com"],
            "bcc": ["bcc@example.com"],
        }
        assert result["emails"] == ["ana@example.com"]

    async def test_to_the_addresses_of_the_contact(self, holded: Holded) -> None:
        holded.answers(httpx.Response(200))
        await call(hd.HoldedSendDocument(), document_type="estimate", document_id=ID)
        assert holded.calls == [f"POST /estimates/{ID}/send"]
        assert holded.sent() == {}

    @pytest.mark.parametrize("document_type", ["invoice", "sales_receipt", "credit_note", "receipt_note"])
    async def test_a_draft_is_approved_first(self, holded: Holded, document_type: str) -> None:
        holded.answers(answer(document()))
        with pytest.raises(ValueError, match="is a draft. Approve it first"):
            await call(hd.HoldedSendDocument(), document_type=document_type, document_id=ID)
        assert len(holded.requests) == 1

    @pytest.mark.parametrize("emails", [[], ["ana"], ["ana@example.com, eva@example.com"], ["a@b\nc"]])
    async def test_addresses_that_are_not(self, holded: Holded, emails: list[str]) -> None:
        with pytest.raises(ValueError, match="emails"):
            await call(hd.HoldedSendDocument(), document_type="estimate", document_id=ID, emails=emails)
        assert not holded.requests


class TestRecordPayment:
    @pytest.mark.parametrize("document_type", types_that("pay"))
    async def test_each_type(self, holded: Holded, document_type: str) -> None:
        holded.answers(answer({"status": "partial"}, 201))
        result = await call(
            hd.HoldedRecordPayment(),
            document_type=document_type,
            document_id=ID,
            amount=99.9,
            date="2026-01-20",
            currency="EUR",
            bank_account_id=OTHER,
            description="Transfer",
        )
        assert holded.calls == [f"POST {ONE[document_type]}/{ID}/payments"]
        assert holded.sent() == {
            "amount": "99.90",
            "date": "2026-01-20",
            "currency": "EUR",
            "treasury_id": OTHER,
            "description": "Transfer",
        }
        assert result == {"id": ID, "amount": "99.90", "status": "partial"}

    @pytest.mark.parametrize(
        ("changes", "said"),
        [
            ({"amount": 0}, "amount"),
            ({"amount": -5}, "amount"),
            ({"amount": 10.005}, "two decimals"),
            ({"amount": float("inf")}, "amount"),
            ({"date": "yesterday"}, "not a day"),
        ],
    )
    async def test_refused_before_asking(self, holded: Holded, changes: dict[str, Any], said: str) -> None:
        arguments = {"document_type": "invoice", "document_id": ID, "amount": 10, "date": "2026-01-20"} | changes
        with pytest.raises(ValueError, match=said):
            await call(hd.HoldedRecordPayment(), **arguments)
        assert not holded.requests

    @pytest.mark.parametrize("left_out", ["amount", "date"])
    def test_what_holded_would_guess_is_required(self, left_out: str) -> None:
        """Without an amount Holded records the whole document as paid."""
        assert hd.HoldedRecordPayment().params_model.model_fields[left_out].is_required()


class TestCancelAndDelete:
    @pytest.mark.parametrize("document_type", types_that("cancel"))
    async def test_cancel(self, holded: Holded, document_type: str) -> None:
        holded.answers(httpx.Response(200))
        result = await call(hd.HoldedCancelDocument(), document_type=document_type, document_id=ID)
        assert holded.calls == [f"POST {ONE[document_type]}/{ID}/cancel"]
        assert result == {"id": ID, "cancelled": True}

    @pytest.mark.parametrize("document_type", types_that("delete"))
    async def test_delete(self, holded: Holded, document_type: str) -> None:
        holded.answers(httpx.Response(204))
        result = await call(hd.HoldedDeleteDocument(), document_type=document_type, document_id=ID)
        assert holded.calls == [f"DELETE {ONE[document_type]}/{ID}"]
        assert result == {"id": ID, "deleted": True}

    async def test_an_issued_invoice_is_not_deleted(self, holded: Holded) -> None:
        holded.answers(problem(422, "Document is approved or reported and cannot be deleted"))
        with pytest.raises(HoldedError, match="cannot be deleted.*corrected with a credit note") as caught:
            await call(hd.HoldedDeleteDocument(), document_type="invoice", document_id=ID)
        assert caught.value.status == 422

    @pytest.mark.parametrize(("decision", "action"), [("accepted", "accept"), ("rejected", "reject")])
    async def test_answer_an_estimate(self, holded: Holded, decision: str, action: str) -> None:
        holded.answers(httpx.Response(200))
        await call(hd.HoldedAnswerEstimate(), estimate_id=ID, answer=decision, answered_by="Ana", comment="Ok")
        assert holded.calls == [f"POST /estimates/{ID}/{action}"]
        assert holded.sent() == {"name": "Ana", "comment": "Ok"}


# ---------------------------------------------------------------------------
# Contacts
# ---------------------------------------------------------------------------


class TestContacts:
    async def test_by_name(self, holded: Holded) -> None:
        holded.answers(page({"id": CONTACT, "name": "Acme", "iban": "ES00", "bill_address": {}}, cursor="next"))
        result = await call(hd.HoldedListContacts(), name="acm")
        assert holded.calls == ["GET /contacts/search"]
        assert holded.params() == {"name": "acm", "limit": "20"}
        assert result["items"] == [{"id": CONTACT, "name": "Acme"}]
        assert result["next_cursor"] == "next"

    async def test_by_exact_fields(self, holded: Holded) -> None:
        holded.answers(page())
        await call(
            hd.HoldedListContacts(),
            tax_number="B12345678",
            email="ana@example.com",
            phone="930000000",
            mobile="600000000",
            custom_id="7",
            contact_type="supplier",
        )
        assert holded.calls == ["GET /contacts"]
        assert holded.params() == {
            "code": "B12345678",
            "email": "ana@example.com",
            "phone": "930000000",
            "mobile": "600000000",
            "custom_id": "7",
            "type": "supplier",
            "limit": "20",
        }

    async def test_a_name_goes_alone(self, holded: Holded) -> None:
        with pytest.raises(ValueError, match="searches by name on its own"):
            await call(hd.HoldedListContacts(), name="acme", contact_type="client")
        assert not holded.requests

    CONTACT = {
        "contact_type": "client",
        "tax_number": "B12345678",
        "vat_number": "ESB12345678",
        "address": {"address": "Gran Via 1", "city": "Madrid", "country_code": "ES"},
        "due_days": 30,
        "payment_method_id": OTHER,
        "sales_taxes": ["s_iva_21"],
        "purchase_taxes": ["p_iva_21"],
    }
    BODY = {
        "type": "client",
        "code": "B12345678",
        "vat_number": "ESB12345678",
        "bill_address": {"address": "Gran Via 1", "city": "Madrid", "country_code": "ES"},
        "defaults": {
            "due_days": 30,
            "payment_method": OTHER,
            "sales_tax": ["s_iva_21"],
            "purchases_tax": ["p_iva_21"],
        },
    }

    async def test_create(self, holded: Holded) -> None:
        holded.answers(page(), created(CONTACT))
        result = await call(hd.HoldedCreateContact(), name="Acme", tags=["vip"], **self.CONTACT)
        assert holded.calls == ["GET /contacts", "POST /contacts"]
        assert holded.params(0) == {"code": "B12345678", "limit": "1"}
        assert holded.sent() == {"name": "Acme", "is_person": False, "tags": ["vip"], **self.BODY}
        assert result == {"id": CONTACT, "name": "Acme"}

    async def test_the_same_tax_number_twice(self, holded: Holded) -> None:
        holded.answers(page({"id": OTHER, "name": "Acme SL"}))
        with pytest.raises(ValueError, match=rf"already belongs to the contact {OTHER} \(Acme SL\)"):
            await call(hd.HoldedCreateContact(), name="Acme", tax_number="B12345678")
        assert len(holded.requests) == 1
        holded.answers(created(CONTACT))
        await call(hd.HoldedCreateContact(), name="Acme", tax_number="B12345678", allow_duplicate=True)
        assert holded.calls[1:] == ["POST /contacts"]

    async def test_without_a_tax_number_there_is_nothing_to_look_up(self, holded: Holded) -> None:
        holded.answers(created(CONTACT))
        await call(hd.HoldedCreateContact(), name="Ana", is_person=True)
        assert holded.calls == ["POST /contacts"]
        assert holded.sent() == {"name": "Ana", "is_person": True}

    async def test_update_sends_only_the_changes(self, holded: Holded) -> None:
        holded.answers(answer({"status": 1}))
        result = await call(
            hd.HoldedUpdateContact(), contact_id=CONTACT, add_tags=["a"], remove_tags=["b"], phone="", **self.CONTACT
        )
        assert holded.calls == [f"PATCH /contacts/{CONTACT}"]
        assert holded.sent() == {"add_tags": ["a"], "remove_tags": ["b"], "phone": "", **self.BODY}
        assert result["changed"] == sorted(holded.sent())

    @pytest.mark.parametrize("changes", [{}, {"address": {}}])
    async def test_nothing_to_update(self, holded: Holded, changes: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="Nothing to change"):
            await call(hd.HoldedUpdateContact(), contact_id=CONTACT, **changes)
        assert not holded.requests

    @pytest.mark.parametrize("cls", [hd.HoldedCreateContact, hd.HoldedUpdateContact])
    def test_bank_details_cannot_be_changed(self, cls: Callable[..., Tool]) -> None:
        """Changing where a supplier is paid is how invoices are hijacked."""
        assert not {"iban", "swift", "sepa_ref", "sepa_date"} & set(cls().params_model.model_fields)


# ---------------------------------------------------------------------------
# Products and stock
# ---------------------------------------------------------------------------


STORED = {
    "id": PRODUCT,
    "kind": "simple",
    "name": "T-shirt",
    "description": None,
    "price": "19.95123400",
    "taxes": ["s_iva_21"],
    "total": "24.14",
    "has_stock": True,
    "stock": "15.3",
    "barcode": "8400000000000",
    "sku": "TS-1",
    "cost": "5.00000000",
    "purchase_price": None,
    "weight": "0.20000000",
    "tags": ["summer"],
    "for_sale": True,
    "for_purchase": False,
    "archived": False,
    "warehouse_id": OTHER,
    "sales_channel_id": None,
    "exp_account_id": None,
    "attributes": [{"id": OTHER, "name": "Material", "value": "Cotton"}],
    "variants": [],
    "pack_items": None,
}


class TestProducts:
    async def test_list(self, holded: Holded) -> None:
        holded.answers(page(STORED))
        result = await call(hd.HoldedListProducts(), name="shirt")
        assert holded.calls == ["GET /products"]
        assert holded.params() == {"name": "shirt", "limit": "20"}
        assert result["items"][0]["stock"] == "15.3"
        assert "attributes" not in result["items"][0]

    async def test_create(self, holded: Holded) -> None:
        holded.answers(created(PRODUCT))
        await call(
            hd.HoldedCreateProduct(), name="T-shirt", price=19.95, cost=5, taxes=["s_iva_21"], stock=10, weight=0.2
        )
        assert holded.calls == ["POST /products"]
        assert holded.sent() == {
            "name": "T-shirt",
            "kind": "simple",
            "has_stock": True,
            "for_sale": True,
            "for_purchase": True,
            "price": "19.95",
            "cost": "5",
            "taxes": ["s_iva_21"],
            "stock": 10,
            "weight": 0.2,
        }

    async def test_stock_of_a_product_that_keeps_none(self, holded: Holded) -> None:
        with pytest.raises(ValueError, match="stock needs has_stock"):
            await call(hd.HoldedCreateProduct(), name="Advice", has_stock=False, stock=1)
        assert not holded.requests

    async def test_update_keeps_the_rest(self, holded: Holded) -> None:
        holded.answers(answer(STORED), answer({"id": PRODUCT}))
        result = await call(hd.HoldedUpdateProduct(), product_id=PRODUCT, cost=6.5, archived=True)
        assert holded.calls == [f"GET /products/{PRODUCT}", f"PUT /products/{PRODUCT}"]
        assert holded.requests[0].headers["x-decimals"] == "8"
        assert holded.sent() == {
            "name": "T-shirt",
            "sku": "TS-1",
            "barcode": "8400000000000",
            "price": "19.951234",
            "cost": "6.5",
            "weight": 0.2,
            "tags": ["summer"],
            "taxes": ["s_iva_21"],
            "for_sale": True,
            "for_purchase": False,
            "archived": True,
            "warehouse_id": OTHER,
            "attributes": [{"id": OTHER, "value": "Cotton"}],
        }
        assert result["changed"] == ["archived", "cost"]

    async def test_update_keeps_what_a_pack_holds(self, holded: Holded) -> None:
        pack = STORED | {"kind": "pack", "pack_items": [{"product_selection": f"{ID}#{OTHER}", "units": "2.5"}]}
        holded.answers(answer(pack), answer({"id": PRODUCT}))
        await call(hd.HoldedUpdateProduct(), product_id=PRODUCT, name="Pack")
        assert holded.sent()["pack_items"] == [{"product_selection": f"{ID}#{OTHER}", "units": 2.5}]

    @pytest.mark.parametrize("kind", ["variants", "lots", "serialnumbers"])
    async def test_update_does_not_replace_variants(self, holded: Holded, kind: str) -> None:
        holded.answers(answer(STORED | {"kind": kind}))
        with pytest.raises(ValueError, match=f"would replace the {kind}"):
            await call(hd.HoldedUpdateProduct(), product_id=PRODUCT, price=1)
        assert len(holded.requests) == 1

    async def test_nothing_to_update(self, holded: Holded) -> None:
        with pytest.raises(ValueError, match="Nothing to change"):
            await call(hd.HoldedUpdateProduct(), product_id=PRODUCT)
        assert not holded.requests


class TestStock:
    async def test_of_a_product(self, holded: Holded) -> None:
        holded.answers(answer({"product_id": PRODUCT, "available": "12"}))
        result = await call(hd.HoldedGetProductStock(), product_id=PRODUCT)
        assert holded.calls == [f"GET /products/{PRODUCT}/stock"]
        assert result["available"] == "12"

    async def test_adjust(self, holded: Holded) -> None:
        holded.answers(httpx.Response(200))
        await call(
            hd.HoldedAdjustStock(),
            product_id=PRODUCT,
            warehouse_id=OTHER,
            change=-3,
            variant_id=ID,
            reason="Broken",
        )
        assert holded.calls == [f"PUT /products/{PRODUCT}/stock"]
        assert holded.sent() == {
            "warehouse_id": OTHER,
            "variant_id": ID,
            "stock_variation": -3,
            "description": "Broken",
        }

    async def test_adjust_by_nothing(self, holded: Holded) -> None:
        with pytest.raises(ValueError, match="nothing to adjust"):
            await call(hd.HoldedAdjustStock(), product_id=PRODUCT, warehouse_id=OTHER, change=0)
        assert not holded.requests

    async def test_warehouses(self, holded: Holded) -> None:
        holded.answers(answer({"items": [{"id": OTHER, "name": "Main", "default": True}, {"id": ID, "name": "Shop"}]}))
        result = await call(hd.HoldedListWarehouses(), limit=1)
        assert holded.calls == ["GET /warehouses"]
        assert result == {"items": [{"id": OTHER, "name": "Main", "default": True}], "count": 1, "total": 2}

    async def test_of_a_warehouse(self, holded: Holded) -> None:
        holded.answers(
            page(
                {"product_id": PRODUCT, "variant_id": None, "stock": "10"},
                {"product_id": OTHER, "variant_id": None, "stock": "9.5"},
                {"product_id": ID, "variant_id": None, "stock": "-2"},
                cursor="next",
            )
        )
        result = await call(hd.HoldedListWarehouseStock(), warehouse_id=OTHER, at_most=9.5, limit=1)
        assert holded.calls == [f"GET /warehouses/{OTHER}/stock"]
        assert result == {
            "items": [{"product_id": ID, "variant_id": None, "stock": "-2"}],
            "count": 1,
            "matches_in_page": 2,
            "has_more": True,
            "next_cursor": "next",
        }

    async def test_of_a_warehouse_for_some_products(self, holded: Holded) -> None:
        holded.answers(page({"product_id": PRODUCT, "stock": "10"}, {"product_id": OTHER, "stock": "1"}))
        result = await call(hd.HoldedListWarehouseStock(), warehouse_id=OTHER, product_ids=[PRODUCT], cursor="abc")
        assert holded.params() == {"cursor": "abc"}
        assert result["items"] == [{"product_id": PRODUCT, "stock": "10"}]


# ---------------------------------------------------------------------------
# Treasury and accounting
# ---------------------------------------------------------------------------


class TestTreasury:
    @pytest.mark.parametrize(("direction", "kind"), [("received", "collection"), ("paid", "payment")])
    async def test_payments(self, holded: Holded, direction: str, kind: str) -> None:
        holded.answers(page({"id": ID, "amount": "10.00", "contact_name": "Acme"}))
        await call(
            hd.HoldedListPayments(),
            direction=direction,
            start_date="2026-01-01",
            end_date="2026-01-31",
            document_id=ID,
            bank_account_id=OTHER,
        )
        assert holded.calls == ["GET /payments"]
        assert holded.params() == {
            "type": kind,
            "start_date": "2026-01-01",
            "end_date": "2026-01-31",
            "document_id": ID,
            "banking_account_id": OTHER,
            "limit": "20",
        }

    @pytest.mark.parametrize(("include_archived", "archived"), [(False, {"archived": "false"}), (True, {})])
    async def test_bank_accounts(self, holded: Holded, include_archived: bool, archived: dict[str, str]) -> None:
        holded.answers(page({"id": OTHER, "name": "Main", "balance": "1000.00"}))
        await call(hd.HoldedListBankAccounts(), account_type="bank", include_archived=include_archived)
        assert holded.calls == ["GET /treasury/accounts"]
        assert holded.params() == {"type": "bank", "limit": "20"} | archived

    async def test_bank_movements(self, holded: Holded) -> None:
        holded.answers(page({"id": ID, "amount": "-10.00"}))
        await call(hd.HoldedListBankMovements(), bank_account_id=OTHER, start_date="2026-01-01", status="pending")
        assert holded.calls == [f"GET /treasury/accounts/{OTHER}/bank-movements"]
        assert holded.params() == {"start_date": "2026-01-01", "status": "pending", "limit": "20"}


class TestAccounting:
    async def test_taxes(self, holded: Holded) -> None:
        taxes = [
            {"key": "s_iva_21", "name": "IVA 21%", "amount": "21", "scope": "sales", "status": True, "id": ID},
            {"key": "p_iva_21", "name": "IVA 21%", "amount": "21", "scope": "purchases", "status": True},
            {"key": "s_iva_18", "name": "IVA 18%", "amount": "18", "scope": "sales", "status": False},
            {"key": "s_ret_15", "name": "Retención 15%", "amount": "-15", "scope": "sales", "status": True},
        ]
        holded.answers(answer({"items": taxes}), answer({"items": taxes}))
        sales = await call(hd.HoldedListTaxes(), scope="sales")
        assert holded.calls == ["GET /taxes"]
        assert [tax["key"] for tax in sales["items"]] == ["s_iva_21", "s_ret_15"]
        found = await call(hd.HoldedListTaxes(), text="iva 21")
        assert [tax["key"] for tax in found["items"]] == ["s_iva_21", "p_iva_21"]

    async def test_accounts(self, holded: Holded) -> None:
        accounts = [{"id": ID, "number": 70000000 + index, "name": "Ventas"} for index in range(30)]
        holded.answers(answer({"items": accounts}), answer({"items": []}))
        result = await call(hd.HoldedListAccounts(), text="ventas")
        assert holded.calls == ["GET /accounting-accounts"]
        assert holded.params() == {"text": "ventas", "include_contact_accounts": "false"}
        assert (result["count"], result["total"]) == (20, 30)
        await call(hd.HoldedListAccounts(), include_unused=True, include_contact_accounts=True)
        assert holded.params() == {"include_empty": "true", "include_contact_accounts": "true"}

    async def test_ledger(self, holded: Holded) -> None:
        holded.answers(page({"id": ID, "account": 70000000, "debit": "0.00", "credit": "100.00"}))
        await call(hd.HoldedListLedgerEntries(), start_date="2026-01-01", end_date="2026-01-31", account=70000000)
        assert holded.calls == ["GET /ledger-entries"]
        assert holded.params() == {
            "start_date": "2026-01-01",
            "end_date": "2026-01-31",
            "account": "70000000",
            "limit": "20",
        }

    async def test_new_entry(self, holded: Holded) -> None:
        holded.answers(created())
        result = await call(
            hd.HoldedCreateLedgerEntry(),
            date="2026-01-31",
            notes="Rent",
            lines=[
                {"account": 62100000, "debit": 0.1, "description": "January"},
                {"account": 62100000, "debit": 0.2},
                {"account": 57200000, "credit": 0.3, "tags": ["rent"]},
            ],
        )
        assert holded.calls == ["POST /ledger-entries"]
        assert holded.sent() == {
            "date": "2026-01-31",
            "notes": "Rent",
            "lines": [
                {"account": 62100000, "debit": "0.10", "credit": "0.00", "description": "January"},
                {"account": 62100000, "debit": "0.20", "credit": "0.00"},
                {"account": 57200000, "debit": "0.00", "credit": "0.30", "tags": ["rent"]},
            ],
        }
        assert result == {"id": ID, "total": "0.30"}

    @pytest.mark.parametrize(
        ("lines", "said"),
        [
            ([{"account": 1, "debit": 10}, {"account": 2, "credit": 9.99}], "does not balance: 10.00 in debit"),
            ([{"account": 1, "debit": 10, "credit": 10}, {"account": 2, "credit": 10}], "Line 1 needs"),
            ([{"account": 1, "debit": 10}, {"account": 2}], "Line 2 needs"),
            ([{"account": 1, "debit": 0.001}, {"account": 2, "credit": 0.001}], "two decimals"),
            ([{"account": 1, "debit": 10}], "lines"),
            ([{"account": 1, "debit": -10}, {"account": 2, "credit": -10}], "debit"),
        ],
        ids=["unbalanced", "both", "neither", "decimals", "one line", "negative"],
    )
    async def test_an_entry_that_is_wrong(self, holded: Holded, lines: list[dict[str, Any]], said: str) -> None:
        with pytest.raises(ValueError, match=said):
            await call(hd.HoldedCreateLedgerEntry(), date="2026-01-31", lines=lines)
        assert not holded.requests


class TestSettings:
    @pytest.mark.parametrize(
        ("kind", "path"),
        [("sales_accounts", "/sales-channels"), ("expenses_accounts", "/expenses-accounts")],
    )
    async def test_accounts(self, holded: Holded, kind: str, path: str) -> None:
        holded.answers(answer({"items": [{"id": ID, "name": "Office", "account_num": 6290001, "color": "#FF5733"}]}))
        result = await call(hd.HoldedListSettings(), kind=kind)
        assert holded.calls == [f"GET {path}"]
        assert result == {"items": [{"id": ID, "name": "Office", "account_num": 6290001}], "count": 1, "total": 1}

    @pytest.mark.parametrize(("kind", "path"), [("payment_methods", "/payment-methods"), ("users", "/account/users")])
    async def test_pages(self, holded: Holded, kind: str, path: str) -> None:
        holded.answers(page({"id": ID, "name": "x"}, cursor="next"))
        result = await call(hd.HoldedListSettings(), kind=kind, cursor="abc")
        assert holded.calls == [f"GET {path}"]
        assert holded.params() == {"limit": "20", "cursor": "abc"}
        assert result["next_cursor"] == "next"

    async def test_numbering_series(self, holded: Holded) -> None:
        names = {"proforma": "proform", "purchase_order": "order", "receipt_note": "receiptnote"}
        names |= {"purchase_shipment": "purchaseshipment", "purchase_refund": "purchaserefund"}
        for document_type, theirs in names.items():
            holded.answers(answer({"items": [{"id": ID, "name": "Main", "format": "F%%%%"}]}))
            await call(hd.HoldedListSettings(), kind="numbering_series", document_type=document_type)
            assert holded.calls[-1] == f"GET /numbering-series/{theirs}"

    async def test_task_options(self, holded: Holded) -> None:
        holded.answers(answer({"statuses": [{"id": "done", "name": "Done", "kind": "done", "color": "x"}], "tags": []}))
        result = await call(hd.HoldedListSettings(), kind="task_options")
        assert holded.calls == ["GET /projects/task-settings"]
        assert result["statuses"] == [{"id": "done", "name": "Done", "kind": "done"}]
        assert result["priorities"] == []

    @pytest.mark.parametrize(
        "arguments",
        [
            {"kind": "numbering_series"},
            {"kind": "users", "document_type": "invoice"},
            {"kind": "numbering_series", "document_type": "purchase_receipt"},
        ],
    )
    async def test_refused_before_asking(self, holded: Holded, arguments: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="document_type goes with|no numbering series"):
            await call(hd.HoldedListSettings(), **arguments)
        assert not holded.requests


# ---------------------------------------------------------------------------
# CRM and projects
# ---------------------------------------------------------------------------


class Generations(NamedTuple):
    """A reading of the CRM or of Projects, and where each generation of them answers it."""

    tool: Callable[..., Tool]
    arguments: dict[str, str]
    current: str
    previous: str
    whole: str | None = None
    """The same list without filters, for those that can be refused because of what they ask for."""


GENERATIONS = [
    Generations(hd.HoldedListFunnels, {}, "/crm/funnels", "/funnels"),
    Generations(hd.HoldedListDeals, {"funnel_id": ID}, "/crm/deals", "/leads", "/crm/deals"),
    Generations(hd.HoldedGetDeal, {"deal_id": ID}, f"/crm/deals/{ID}", f"/leads/{ID}", "/crm/deals"),
    Generations(hd.HoldedListProjects, {"text": "web"}, "/projects/projects", "/projects"),
    Generations(hd.HoldedListProjectTasks, {"project_id": ID}, "/projects/tasks", "/tasks", whole="/projects/projects"),
]


def by_path(reading: Generations) -> str:
    return reading.previous.strip("/").replace(ID, "one")


class TestBothGenerations:
    """Accounts that Holded has not moved to the current CRM or Projects get 403 from them."""

    @pytest.mark.parametrize("reading", GENERATIONS, ids=by_path)
    async def test_the_current_one(self, holded: Holded, reading: Generations) -> None:
        holded.answers(page())
        result = await call(reading.tool(), **reading.arguments)
        assert holded.calls == [f"GET {reading.current}"]
        assert result["module"] == "current"

    @pytest.mark.parametrize("reading", GENERATIONS, ids=by_path)
    async def test_an_account_on_the_previous_one(self, holded: Holded, reading: Generations) -> None:
        refused = [path for path in (reading.current, reading.whole) if path]
        holded.answers(*[problem(403) for _ in refused], page())
        result = await call(reading.tool(), **reading.arguments)
        assert holded.calls == [f"GET {path}" for path in (*refused, reading.previous)]
        assert result["module"] == "previous"

    @pytest.mark.parametrize("reading", [reading for reading in GENERATIONS if reading.whole], ids=by_path)
    async def test_something_the_key_cannot_reach(self, holded: Holded, reading: Generations) -> None:
        """The account is on the current one: an empty list from the previous one would be a lie."""
        holded.answers(problem(403, "Funnel out of reach"), page())
        with pytest.raises(HoldedError, match="Funnel out of reach"):
            await call(reading.tool(), **reading.arguments)
        assert holded.calls == [f"GET {reading.current}", f"GET {reading.whole}"]

    @pytest.mark.parametrize("reading", GENERATIONS, ids=by_path)
    async def test_a_key_without_permission(self, holded: Holded, reading: Generations) -> None:
        holded.answers(problem(403, "First"), *[problem(403, "Another") for _ in range(2 if reading.whole else 1)])
        with pytest.raises(HoldedError, match="First.*still on the previous") as caught:
            await call(reading.tool(), **reading.arguments)
        assert caught.value.status == 403

    @pytest.mark.parametrize("reading", GENERATIONS, ids=by_path)
    async def test_other_errors_stay(self, holded: Holded, reading: Generations) -> None:
        holded.answers(problem(404, "Gone"))
        with pytest.raises(HoldedError, match="Gone"):
            await call(reading.tool(), **reading.arguments)
        assert len(holded.requests) == 1


class TestCrm:
    async def test_filters_only_the_current_one_has(self, holded: Holded) -> None:
        for filters in ({"status": "won"}, {"owner_id": ID}, {"search": "web"}):
            holded.answers(problem(403, "No"))
            with pytest.raises(HoldedError, match="No"):
                await call(hd.HoldedListDeals(), **filters)
        assert holded.calls == ["GET /crm/deals"] * 3

    async def test_the_deals_of_the_previous_one(self, holded: Holded) -> None:
        holded.answers(problem(403), problem(403), page({"id": ID, "name": "Web", "value": "100.00", "events": []}))
        result = await call(hd.HoldedListDeals(), funnel_id=ID, stage_id=OTHER, contact_id=CONTACT)
        assert holded.params() == {
            "funnel_id": ID,
            "stage_id": OTHER,
            "contact_id": CONTACT,
            "limit": "20",
            "sort": "-created_at",
        }
        assert result["items"] == [{"id": ID, "name": "Web", "value": "100.00"}]

    DEAL = {
        "name": "Website",
        "amount": 1500.5,
        "currency": "EUR",
        "company_id": CONTACT,
        "owner_id": OTHER,
        "expected_close_date": "2026-03-01",
        "probability": 40,
        "hot": True,
        "custom_fields": [{"field": "source", "value": "web"}, {"field": "old", "value": None}],
    }

    async def test_create(self, holded: Holded) -> None:
        holded.answers(created())
        await call(hd.HoldedCreateDeal(), funnel_id=ID, stage_id=OTHER, **self.DEAL)
        assert holded.calls == ["POST /crm/deals"]
        assert holded.sent() == {"funnel_id": ID, "stage_id": OTHER, **self.DEAL, "amount": "1500.5"}

    async def test_update(self, holded: Holded) -> None:
        holded.answers(httpx.Response(204))
        await call(hd.HoldedUpdateDeal(), deal_id=ID, **self.DEAL)
        assert holded.calls == [f"PATCH /crm/deals/{ID}"]
        assert holded.sent() == {**self.DEAL, "amount": "1500.5"}

    @pytest.mark.parametrize(
        ("changes", "said"),
        [
            ({}, "Nothing to change"),
            ({"currency": "EUR"}, "currency needs an amount"),
            ({"probability": 101}, "probability"),
            ({"expected_close_date": "March"}, "not a day"),
        ],
    )
    async def test_update_refused_before_asking(self, holded: Holded, changes: dict[str, Any], said: str) -> None:
        with pytest.raises(ValueError, match=said):
            await call(hd.HoldedUpdateDeal(), deal_id=ID, **changes)
        assert not holded.requests

    async def test_move(self, holded: Holded) -> None:
        holded.answers(httpx.Response(204))
        await call(hd.HoldedMoveDeal(), deal_id=ID, stage_id=OTHER)
        assert holded.calls == [f"POST /crm/deals/{ID}/move"]
        assert holded.sent() == {"stage_id": OTHER}

    @pytest.mark.parametrize(("status", "action"), [("won", "win"), ("lost", "lose"), ("open", "reopen")])
    async def test_status(self, holded: Holded, status: str, action: str) -> None:
        holded.answers(httpx.Response(204))
        await call(hd.HoldedSetDealStatus(), deal_id=ID, status=status)
        assert holded.calls == [f"POST /crm/deals/{ID}/{action}"]
        assert holded.requests[0].content == b""

    async def test_why_it_was_lost(self, holded: Holded) -> None:
        holded.answers(httpx.Response(204))
        await call(hd.HoldedSetDealStatus(), deal_id=ID, status="lost", lost_reason_id="price", lost_note="Too much")
        assert holded.sent() == {"lost_reason_id": "price", "lost_note": "Too much"}
        with pytest.raises(ValueError, match="go with status 'lost'"):
            await call(hd.HoldedSetDealStatus(), deal_id=ID, status="won", lost_note="?")
        assert len(holded.requests) == 1

    async def test_note(self, holded: Holded) -> None:
        holded.answers(created(OTHER))
        result = await call(hd.HoldedAddDealNote(), deal_id=ID, note="Called")
        assert holded.calls == [f"POST /crm/deals/{ID}/notes"]
        assert holded.sent() == {"body": "Called"}
        assert result == {"id": OTHER, "deal_id": ID}

    async def test_writing_stays_in_the_current_one(self, holded: Holded) -> None:
        holded.answers(problem(403))
        with pytest.raises(HoldedError, match="crm:deals.write.*still on the previous CRM"):
            await call(hd.HoldedCreateDeal(), name="Web", funnel_id=ID, stage_id=OTHER)
        assert len(holded.requests) == 1


class TestProjects:
    async def test_tasks(self, holded: Holded) -> None:
        holded.answers(page({"id": ID, "name": "Draw", "description": "<p>long</p>"}))
        result = await call(
            hd.HoldedListProjectTasks(),
            project_id=ID,
            text="draw",
            only_open=True,
            assignee_id=OTHER,
            due_from="2026-01-01",
            due_to="2026-01-31",
        )
        assert holded.params() == {
            "project_id": ID,
            "text": "draw",
            "open": "true",
            "assignee_id": OTHER,
            "due_from": "2026-01-01",
            "due_to": "2026-01-31",
            "limit": "20",
        }
        assert result["items"] == [{"id": ID, "name": "Draw"}]

    async def test_open_tasks_of_the_previous_one(self, holded: Holded) -> None:
        holded.answers(problem(403), problem(403), page())
        await call(hd.HoldedListProjectTasks(), project_id=ID, only_open=True)
        assert holded.params() == {"project_id": ID, "limit": "20", "status": "open"}

    async def test_filters_only_the_current_one_has(self, holded: Holded) -> None:
        holded.answers(problem(403), problem(403), problem(403))
        for cls, arguments in (
            (hd.HoldedListProjects, {"status": "not_started"}),
            (hd.HoldedListProjectTasks, {"project_id": ID, "assignee_id": OTHER}),
            (hd.HoldedListProjectTasks, {"project_id": ID, "due_to": "2026-01-01"}),
        ):
            with pytest.raises(HoldedError):
                await call(cls(), **arguments)
        assert len(holded.requests) == 3

    async def test_create_task(self, holded: Holded) -> None:
        holded.answers(created())
        body = {
            "project_id": ID,
            "name": "Draw",
            "description": "Home page",
            "assignee_ids": [OTHER],
            "start_date": "2026-01-01",
            "due_date": "2026-01-31",
            "status": "todo",
            "priority": "high",
            "parent_id": PRODUCT,
        }
        await call(hd.HoldedCreateProjectTask(), **body)
        assert holded.calls == ["POST /projects/tasks"]
        assert holded.sent() == body

    async def test_update_task(self, holded: Holded) -> None:
        holded.answers(httpx.Response(204))
        result = await call(
            hd.HoldedUpdateProjectTask(), task_id=ID, status="done", assignee_ids=[], estimated_hours=2.5
        )
        assert holded.calls == [f"PATCH /projects/tasks/{ID}"]
        assert holded.sent() == {"status": "done", "assignee_ids": [], "estimated_hours": 2.5}
        assert result["changed"] == ["assignee_ids", "estimated_hours", "status"]
        with pytest.raises(ValueError, match="Nothing to change"):
            await call(hd.HoldedUpdateProjectTask(), task_id=ID)


class TestEmployees:
    async def test_only_the_directory(self, holded: Holded) -> None:
        private = {
            "ssn": "280000000000",
            "iban": "ES0000000000000000000000",
            "salary": "30000.00",
            "gross": "30000.00",
            "address": {"city": "Madrid"},
            "birth_date": "1990-01-01",
            "phone": "600000000",
            "private_email": "ana.home@example.com",
        }
        shown = {"id": ID, "full_name": "Ana Gil", "email": "ana@example.com", "job_title": "Designer"}
        holded.answers(page(shown | private))
        result = await call(hd.HoldedListEmployees(), search="ana")
        assert holded.calls == ["GET /employees"]
        assert holded.params() == {"search": "ana", "limit": "20"}
        assert result["items"] == [shown]
