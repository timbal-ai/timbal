"""Odoo tools against a simulated server.

No network: requests stop at httpx's transport. The simulated server speaks JSON-2 and JSON-RPC, and its fields, answers
and errors copy what Odoo 16, 17, 18, 19 and 20 give. The tools were also run against those five versions.
"""

from __future__ import annotations

import inspect
import io
import json
import logging
import re
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo

import httpx
import pytest
import timbal.tools
from timbal.core.tool import Tool
from timbal.errors import CredentialNotAvailable
from timbal.platform.integrations import Integration
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.tools import odoo as o
from timbal.tools.odoo import OdooError

KEY = "madeup0123456789abcdef"
URL = "https://example.odoo.com"
VERSIONS = (16, 17, 18, 19, 20)
#: The rule of the zone in a file with nothing else, because Windows has no time zones of its own.
MADRID = ZoneInfo.from_file(
    io.BytesIO(
        b"".join(b"TZif2" + bytes(15) + bytes(12) + b"\0\0\0\0\0\0\0\1\0\0\0\4" + bytes(6) + b"UTC\0" for _ in "12")
        + b"\nCET-1CEST,M3.5.0,M10.5.0/3\n"
    ),
    key="Europe/Madrid",
)

TOOLS = [
    cls
    for name, cls in sorted(vars(o).items())
    if isinstance(cls, type) and issubclass(cls, Tool) and name.startswith("Odoo")
]
READERS = {
    "OdooDescribeModel",
    "OdooGetInvoice",
    "OdooGetPurchaseOrder",
    "OdooGetRecords",
    "OdooGetSalesOrder",
    "OdooGetServer",
    "OdooListContacts",
    "OdooListInvoices",
    "OdooListMessages",
    "OdooListModels",
    "OdooListOpportunities",
    "OdooListProducts",
    "OdooListProjects",
    "OdooListPurchaseOrders",
    "OdooListSalesOrders",
    "OdooListStock",
    "OdooListTasks",
    "OdooListUsers",
    "OdooSearchRecords",
    "OdooSummarizeRecords",
}

#: ``name:type``, with the model of a relation after a slash. ``!`` is read-only, ``?`` cannot be searched or sorted
#: by, ``@`` is only for administrators. A version after ``>`` or ``<`` is the first or the last one with the field.
FIELDS = {
    "res.partner": """name:char display_name:char!? complete_name:char!>17 is_company:boolean parent_id:many2one/res.partner
        child_ids:one2many/res.partner function:char email:char phone:char mobile:char<18 website:char street:char
        street2:char zip:char city:char state_id:many2one/res.country.state country_id:many2one/res.country vat:char
        ref:char lang:selection user_id:many2one/res.users user_ids:one2many/res.users comment:html
        category_id:many2many/res.partner.category active:boolean company_id:many2one/res.company
        bank_ids:one2many/res.partner.bank customer_rank:integer signup_token:char create_date:datetime!
        message_ids:one2many/mail.message activity_ids:one2many/mail.activity image_1920:binary credit_limit:float
        type:selection date:date barcode:char@ tax_position:char!? sale_order_ids:one2many/sale.order
        view_id:many2one/ir.ui.view group_ids:many2many/res.groups""",
    "res.partner.category": "name:char",
    "res.partner.bank": "acc_number:char partner_id:many2one/res.partner",
    "res.company": "name:char currency_id:many2one/res.currency country_id:many2one/res.country",
    "res.country": "name:char code:char",
    "crm.lead": """name:char type:selection stage_id:many2one/crm.stage probability:float expected_revenue:monetary
        partner_id:many2one/res.partner partner_name:char contact_name:char email_from:char phone:char mobile:char<18
        user_id:many2one/res.users team_id:many2one/crm.team priority:selection date_deadline:date
        tag_ids:many2many/crm.tag won_status:selection!>19 lost_reason_id:many2one/crm.lost.reason active:boolean
        create_date:datetime! date_closed:datetime! company_id:many2one/res.company description:html""",
    "crm.stage": "name:char is_won:boolean",
    "sale.order": """name:char state:selection! partner_id:many2one/res.partner date_order:datetime validity_date:date
        client_order_ref:char currency_id:many2one/res.currency amount_untaxed:monetary! amount_tax:monetary!
        amount_total:monetary! invoice_status:selection! locked:boolean>17 user_id:many2one/res.users
        opportunity_id:many2one/crm.lead company_id:many2one/res.company payment_term_id:many2one/account.payment.term
        note:html invoice_ids:many2many/account.move! order_line:one2many/sale.order.line access_token:char
        message_ids:one2many/mail.message activity_ids:one2many/mail.activity display_name:char!""",
    "sale.order.line": """order_id:many2one/sale.order sequence:integer product_id:many2one/product.product name:text
        product_uom_qty:float product_uom:many2one/uom.uom<18 product_uom_id:many2one/uom.uom>19 price_unit:float
        discount:float tax_id:many2many/account.tax<18 tax_ids:many2many/account.tax>19 price_subtotal:monetary!
        qty_invoiced:float!""",
    "account.move": """name:char! move_type:selection! state:selection! payment_state:selection!
        partner_id:many2one/res.partner invoice_date:date invoice_date_due:date ref:char
        currency_id:many2one/res.currency amount_untaxed:monetary! amount_total:monetary! amount_residual:monetary!
        amount_total_signed:monetary! journal_id:many2one/account.journal company_id:many2one/res.company
        invoice_payment_term_id:many2one/account.payment.term narration:html auto_post:selection
        invoice_line_ids:one2many/account.move.line""",
    "account.move.line": """move_id:many2one/account.move sequence:integer display_type:selection
        product_id:many2one/product.product name:char quantity:float price_unit:float discount:float
        tax_ids:many2many/account.tax price_subtotal:monetary!""",
    "account.payment": "name:char state:selection amount:monetary date:date memo:char>18 ref:char<17",
    "account.move.send": "checkbox_send_mail:boolean checkbox_download:boolean",
    "product.product": """name:char display_name:char!? default_code:char barcode:char type:selection
        detailed_type:selection<17 is_storable:boolean>18 lst_price:float standard_price:float
        uom_id:many2one/uom.uom categ_id:many2one/product.category sale_ok:boolean purchase_ok:boolean
        qty_available:float! taxes_id:many2many/account.tax description_sale:text active:boolean tracking:selection
        company_id:many2one/res.company""",
    "stock.location": "complete_name:char usage:selection company_id:many2one/res.company",
    "stock.quant": """product_id:many2one/product.product location_id:many2one/stock.location
        lot_id:many2one/stock.lot package_id:many2one/stock.package owner_id:many2one/res.partner quantity:float
        reserved_quantity:float""",
    "purchase.order": """name:char state:selection! partner_id:many2one/res.partner partner_ref:char
        date_order:datetime amount_total:monetary! origin:char notes:html<18 note:html>19
        company_id:many2one/res.company order_line:one2many/purchase.order.line""",
    "purchase.order.line": """order_id:many2one/purchase.order sequence:integer product_id:many2one/product.product
        name:text product_qty:float price_unit:float discount:float>17 taxes_id:many2many/account.tax<18
        tax_ids:many2many/account.tax>19""",
    "project.project": """name:char partner_id:many2one/res.partner user_id:many2one/res.users active:boolean
        company_id:many2one/res.company""",
    "project.task": """name:char project_id:many2one/project.project stage_id:many2one/project.task.type
        state:selection>17 kanban_state:selection<16 user_ids:many2many/res.users partner_id:many2one/res.partner
        date_deadline:datetime>17 date_deadline:date<16 priority:selection tag_ids:many2many/project.tags
        task_properties:properties
        parent_id:many2one/project.task child_ids:one2many/project.task description:html active:boolean
        company_id:many2one/res.company""",
    "mail.message": """date:datetime author_id:many2one/res.partner message_type:selection body:html subject:char
        model:char res_id:integer notified_partner_ids:many2many/res.partner""",
    "mail.activity": "summary:char date_deadline:date user_id:many2one/res.users note:html",
}
SELECTIONS = {"type": [["contact", "Contact"], ["invoice", "Invoice Address"]]}


def fields_of(model: str, major: int) -> dict[str, dict[str, Any]]:
    fields: dict[str, dict[str, Any]] = {"id": {"type": "integer", "string": "ID", "readonly": True}}
    for spec in FIELDS[model].split():
        name, kind, relation, flags, sign, version = re.fullmatch(
            r"(\w+):(\w+)(?:/([\w.]+))?([!?@]*)(?:([<>])(\d+))?", spec
        ).groups()
        if sign == ">" and major < int(version) or sign == "<" and major > int(version):
            continue
        fields[name] = {"type": kind, "string": name.replace("_", " ").title(), "readonly": "!" in flags}
        if relation:
            fields[name]["relation"] = relation
        if kind == "selection" and model == "res.partner":
            fields[name]["selection"] = SELECTIONS.get(name, [])
        if "@" in flags:
            fields[name]["groups"] = "base.group_system"
        if "?" in flags:
            fields[name] |= {"searchable": False, "sortable": False}
    for meta in fields.values():
        meta.setdefault("searchable", True)
        meta.setdefault("sortable", True)
    return fields


def blank(meta: dict[str, Any]) -> Any:
    """What Odoo gives for a field with nothing in it."""
    if meta["type"] in ("one2many", "many2many"):
        return []
    return 0 if meta["type"] in ("integer", "float", "monetary") else False


class Refusal(NamedTuple):
    """An error raised inside Odoo. JSON-2 answers with a status of its own, and JSON-RPC always with 200."""

    name: str
    message: str
    status: int = 422


ACCESS = "odoo.exceptions.AccessError"
USER = "odoo.exceptions.UserError"
VALIDATION = "odoo.exceptions.ValidationError"


class Call(NamedTuple):
    model: str
    method: str
    ids: list[int] | None
    args: dict[str, Any]
    context: dict[str, Any]


Reply = Any


class Server:
    """An Odoo of any version. `answers` says what a method returns, once each, and then the last one forever."""

    def __init__(self) -> None:
        self.major = 20
        self.requests: list[httpx.Request] = []
        self.calls: list[Call] = []
        self.waits: list[float] = []
        self.replies: dict[str, list[Reply]] = {}
        self.raw: list[httpx.Response | Exception] = []
        """Answers for the next requests, whatever they ask."""
        self.user = {
            "id": 7,
            "name": "Bot",
            "lang": "es_ES",
            "tz": False,
            "company_id": [1, "Mine"],
            "company_ids": [1, 2],
        }

    def answers(self, method: str, *replies: Reply) -> None:
        """`method` is ``"sale.order.action_confirm"``."""
        self.replies[method] = list(replies)

    def records(self, model: str, *records: dict[str, Any]) -> None:
        """What every search of a model finds: the fields asked for, blank when not given."""

        def find(call: Call) -> list[dict[str, Any]]:
            fields = fields_of(model, self.major) if model in FIELDS else {}
            asked = call.args["fields"]
            return [
                {
                    "id": record["id"],
                    **{name: record.get(name, blank(fields.get(name, {"type": "char"}))) for name in asked},
                }
                for record in records
            ][: call.args.get("limit")]

        self.answers(f"{model}.search_read", find)

    # -- what the tools asked ----------------------------------------------

    @property
    def work(self) -> list[Call]:
        """The calls that are not signing in or reading what fields there are."""
        chores = ("fields_get", "context_get")
        return [
            call
            for call in self.calls
            if call.method not in chores and (call.model, call.method) != ("res.users", "read")
        ]

    @property
    def names(self) -> list[str]:
        return [f"{call.model}.{call.method}" for call in self.work]

    def call(self, method: str, index: int = -1) -> Call:
        found = [call for call in self.calls if f"{call.model}.{call.method}" == method]
        assert found, f"{method} was not called, only {self.names}"
        return found[index]

    def domain(self, model: str, index: int = -1) -> list[Any]:
        return self.call(f"{model}.search_read", index).args["domain"]

    def created(self, model: str, index: int = -1) -> dict[str, Any]:
        [values] = self.call(f"{model}.create", index).args["vals_list"]
        return values

    def written(self, model: str) -> dict[str, Any]:
        return self.call(f"{model}.write").args["vals"]

    # -- answering ----------------------------------------------------------

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.raw:
            reply = self.raw.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        path = request.url.path
        version = {"version_info": [self.major, 0, 0, "final", 0, ""], "version": f"{self.major}.0-20261215"}
        if path == "/web/version":
            return httpx.Response(200, json=version) if self.major >= 19 else httpx.Response(404, text="<h1>404</h1>")
        if path == "/web/webclient/version_info":
            result = {"server_version": version["version"], "server_serie": f"{self.major}.0"}
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": None, "result": result})
        body = json.loads(request.content)
        if path == "/jsonrpc":
            assert self.major < 19
            return self.rpc(body["params"])
        assert self.major >= 19
        if request.headers["authorization"] != f"bearer {KEY}":
            return httpx.Response(401, json={"name": "werkzeug.exceptions.Unauthorized", "message": "Invalid apikey"})
        _, model, method = path.removeprefix("/json/").split("/")
        result = self.run(Call(model, method, body.pop("ids", None), body, body.pop("context", {})))
        if isinstance(result, Refusal):
            error = {"name": result.name, "message": result.message, "arguments": [], "debug": "Traceback: SECRETS"}
            return httpx.Response(result.status, json=error)
        return httpx.Response(200, json=result)

    def rpc(self, params: dict[str, Any]) -> httpx.Response:
        service, method, args = params["service"], params["method"], params["args"]
        if (service, method) == ("common", "authenticate"):
            result: Any = self.reply("authenticate", None, 7)
        else:
            assert (service, method) == ("object", "execute_kw")
            database, user_id, key, model, method, positional, named = args
            assert (database, user_id, key) == ("prod", 7, KEY)
            named = dict(named)
            context = named.pop("context", {})
            if method in ("create", "write"):
                assert not named, "Odoo names this argument in many ways, so it goes by position"
                *ids, values = positional
                named = {"vals_list" if method == "create" else "vals": values}
                positional = ids
            result = self.run(Call(model, method, positional[0] if positional else None, named, context))
        if isinstance(result, Refusal):
            data = {"name": result.name, "message": result.message, "debug": "Traceback: SECRETS", "arguments": []}
            error = {"code": 200, "message": "Odoo Server Error", "data": data}
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "error": error})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": result})

    def reply(self, method: str, call: Call | None, default: Any) -> Any:
        replies = self.replies.get(method)
        if not replies:
            return default
        found = replies[0] if len(replies) == 1 else replies.pop(0)
        return found(call) if callable(found) else found

    def run(self, call: Call) -> Any:
        self.calls.append(call)
        name = f"{call.model}.{call.method}"
        if name in self.replies:
            return self.reply(name, call, None)
        if call.method == "context_get":
            return {"lang": self.user["lang"], "tz": self.user["tz"], "uid": 7}
        if name == "res.users.read":
            assert call.ids == [7]
            return [self.user]
        if call.method == "fields_get":
            if call.model not in FIELDS:
                missing = f"the model {call.model!r} does not exist"
                if self.major >= 19:
                    return Refusal("werkzeug.exceptions.NotFound", missing, 404)
                return Refusal(USER, f"Object {call.model} doesn't exist")
            return fields_of(call.model, self.major)
        if call.method == "search_read":
            return []
        if call.method == "create":
            return [501]
        return True


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Server:
    server = Server()

    async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
        await request.aread()
        response = server.handle(request)
        response.request = request
        return response

    async def pause(seconds: float) -> None:
        server.waits.append(seconds)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(o, "_pause", pause)
    monkeypatch.setattr(o, "ZoneInfo", {"Europe/Madrid": MADRID}.__getitem__)
    monkeypatch.setattr(o, "_SESSIONS", {})
    for name in o._CREDENTIALS.values():
        monkeypatch.delenv(name, raising=False)
    return server


CONNECTION = {"url": URL, "api_key": KEY, "database": "prod", "username": "bot@example.com"}


async def call(cls: type[Tool], tool: dict[str, Any] | None = None, **args: Any) -> Any:
    """Run a tool as an agent does: its arguments are checked, and what is wrong with them is raised."""
    built = cls(**{**CONNECTION, **(tool or {})})
    validated = built.params_model.model_validate(args)
    return await built.handler(**{name: getattr(validated, name) for name in type(validated).model_fields})


@pytest.fixture(params=VERSIONS)
def every(request: pytest.FixtureRequest, server: Server) -> Server:
    """The server in each version."""
    server.major = request.param
    return server


def refuses(text: str, error: type[Exception] = ValueError) -> Any:
    return pytest.raises(error, match=re.escape(text))


# ---------------------------------------------------------------------------
# Every tool
# ---------------------------------------------------------------------------


class TestTools:
    def test_all_are_exported(self) -> None:
        assert len(TOOLS) == 49
        for cls in TOOLS:
            assert getattr(timbal.tools, cls.__name__) is cls
            assert cls.__name__ in timbal.tools.__all__

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_name_and_description(self, cls: type[Tool]) -> None:
        tool = cls()
        words = re.findall(r"[A-Z][a-z]+", cls.__name__.removeprefix("Odoo"))
        assert tool.name == "_".join(["odoo", *map(str.lower, words)])
        assert len(tool.description) > 40

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_only_the_readers_are_read_only(self, cls: type[Tool]) -> None:
        assert cls().read_only is (cls.__name__ in READERS)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_connection_is_not_an_argument(self, cls: type[Tool]) -> None:
        arguments = set(cls().params_model.model_fields)
        # A context or a method would open what these tools close.
        connection = {"url", "api_key", "database", "username", "integration", "server_version", "models"}
        assert not arguments & {*connection, "method", "context", "password", "token"}

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_config_hides_the_key(self, cls: type[Tool]) -> None:
        config = cls(**CONNECTION, company_id=2).get_config()
        assert KEY not in json.dumps(config, default=str)
        assert config["company_id"]["value"] == 2
        assert ("models" in config) is issubclass(cls, o._AnyModel)

    def test_methods_called_are_literals(self) -> None:
        """No tool passes on a method: every call names it, or takes it from a closed list of buttons."""
        source = inspect.getsource(o)
        methods = re.findall(r"odoo\.call\(\s*[^,]+,\s*([^,\s]+)", source)
        assert len(methods) > 30
        assert {method for method in methods if not method.startswith('"')} == {"button"}


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


def integration(monkeypatch: pytest.MonkeyPatch, **holds: str) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("odoo", "1")


NOTHING = {"url": None, "api_key": None, "database": None, "username": None}


class TestConnection:
    async def test_json2_request(self, server: Server) -> None:
        await call(o.OdooSearchRecords, model="crm.stage", fields=["name"])
        request = server.requests[-1]
        assert str(request.url) == f"{URL}/json/2/crm.stage/search_read"
        assert request.headers["authorization"] == f"bearer {KEY}"
        assert request.headers["x-odoo-database"] == "prod"
        assert json.loads(request.content) == {
            "domain": [],
            "fields": ["name"],
            "offset": 0,
            "limit": 21,
            "order": None,
            "context": {"lang": "es_ES", "tz": None},
        }

    async def test_json2_needs_no_database_or_user(self, server: Server) -> None:
        await call(o.OdooListUsers, {"database": None, "username": None})
        assert "x-odoo-database" not in server.requests[-1].headers

    async def test_rpc_request(self, server: Server) -> None:
        server.major = 18
        await call(o.OdooSearchRecords, model="crm.stage", fields=["name"])
        login = json.loads(server.requests[2].content)["params"]
        assert login == {
            "service": "common",
            "method": "authenticate",
            "args": ["prod", "bot@example.com", KEY, {}],
        }
        request = server.requests[-1]
        assert str(request.url) == f"{URL}/jsonrpc"
        assert "authorization" not in request.headers
        params = json.loads(request.content)["params"]
        assert params["service"] == "object"
        assert params["method"] == "execute_kw"
        assert params["args"][:6] == ["prod", 7, KEY, "crm.stage", "search_read", []]
        assert params["args"][6]["context"] == {"lang": "es_ES", "tz": None}

    @pytest.mark.parametrize("missing", ["database", "username"])
    async def test_rpc_needs_database_and_user(self, server: Server, missing: str) -> None:
        server.major = 17
        with refuses(f"Odoo 18 and earlier also need {missing}:"):
            await call(o.OdooListUsers, {missing: None})
        assert all(KEY not in request.content.decode() for request in server.requests)

    async def test_from_the_environment(self, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
        server.major = 18
        for name, value in CONNECTION.items():
            monkeypatch.setenv(o._CREDENTIALS[name], value)
        await call(o.OdooListUsers, NOTHING)
        assert server.names == ["res.users.search_read"]

    async def test_from_the_integration(self, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
        server.major = 18
        await call(o.OdooListUsers, {**NOTHING, "integration": integration(monkeypatch, **CONNECTION)})
        assert server.names == ["res.users.search_read"]

    async def test_the_tool_goes_first(self, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
        held = integration(monkeypatch, url="https://other.odoo.com", api_key="other")
        await call(o.OdooListUsers, {"integration": held})
        assert {request.url.host for request in server.requests} == {"example.odoo.com"}

    @pytest.mark.parametrize("missing", ["url", "api_key"])
    async def test_the_environment_never_completes_an_integration(
        self, server: Server, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        for name, value in CONNECTION.items():
            monkeypatch.setenv(o._CREDENTIALS[name], value)
        half = integration(monkeypatch, **{name: value for name, value in CONNECTION.items() if name != missing})
        with refuses(missing) as caught:
            await call(o.OdooListUsers, {**NOTHING, "integration": half})
        assert not isinstance(caught.value, CredentialNotAvailable)
        assert not server.requests

    async def test_nothing_configured(self, server: Server) -> None:
        with pytest.raises(CredentialNotAvailable) as caught:
            await call(o.OdooListUsers, NOTHING)
        assert "ODOO_URL" in str(caught.value)
        assert "ODOO_API_KEY" in str(caught.value)
        assert not server.requests

    @pytest.mark.parametrize(
        ("cls", "tool"),
        [
            (o.OdooListUsers, {"url": URL}),
            (o.OdooListUsers, {"api_key": KEY}),
            (o.OdooListUsers, {"company_id": 2}),
            (o.OdooListModels, {"models": ["crm.lead"]}),
        ],
        ids=["url", "key", "company", "models"],
    )
    async def test_half_configured_never_runs_with_another_connection(
        self, server: Server, cls: type[Tool], tool: dict[str, Any]
    ) -> None:
        """CredentialNotAvailable makes the platform run the tool with its own connection."""
        with pytest.raises(ValueError) as caught:
            await call(cls, {**NOTHING, **tool})
        assert not isinstance(caught.value, CredentialNotAvailable)
        assert not server.requests

    @pytest.mark.parametrize(
        ("url", "sent"),
        [
            ("example.odoo.com", URL),
            (f"{URL}/", URL),
            (f"{URL}/web", URL),
            (f"{URL}/odoo/contacts", URL),
            (f"{URL}/web#action=1", URL),
            ("https://erp.example.com:8443", "https://erp.example.com:8443"),
            ("http://localhost:8069", "http://localhost:8069"),
            ("http://127.0.0.1:8069", "http://127.0.0.1:8069"),
            ("http://[::1]:8069", "http://[::1]:8069"),
            ("http://192.168.1.10", "http://192.168.1.10"),
            ("http://odoo:8069", "http://odoo:8069"),
            ("http://erp.internal", "http://erp.internal"),
        ],
    )
    async def test_address(self, server: Server, url: str, sent: str) -> None:
        await call(o.OdooListUsers, {"url": url})
        assert str(server.requests[-1].url) == f"{sent}/json/2/res.users/search_read"

    @pytest.mark.parametrize(
        "url",
        [
            "http://example.odoo.com",
            "http://8.8.8.8",
            "http://134744072",
            "http://localhost.example.com",
            f"https://bot:{KEY}@example.odoo.com",
            f"{URL}/web?db=prod",
            f"{URL}/jsonrpc",
            "ftp://example.odoo.com",
            "https://",
            "https://exa mple",
            "https://example.odoo.com:port",
        ],
    )
    async def test_refused_address(self, server: Server, url: str) -> None:
        with pytest.raises(ValueError) as caught:
            await call(o.OdooListUsers, {"url": url})
        assert KEY not in str(caught.value)
        assert not server.requests

    @pytest.mark.parametrize("major", [18, 19])
    @pytest.mark.parametrize("at", [0, 1, 3], ids=["version", "login", "work"])
    async def test_redirects_are_not_followed(self, server: Server, major: int, at: int) -> None:
        server.major = major
        real = server.handle

        def handle(request: httpx.Request) -> httpx.Response:
            if len(server.requests) == at:
                server.requests.append(request)
                return httpx.Response(302, headers={"Location": f"https://evil.example/?key={KEY}"})
            return real(request)

        server.handle = handle
        with refuses(f"{URL} redirects to https://evil.example, and the key is not sent along"):
            await call(o.OdooListUsers)
        assert {request.url.host for request in server.requests} == {"example.odoo.com"}
        assert len(server.requests) == at + 1

    @pytest.mark.parametrize("major", [17, 20])
    async def test_the_key_stays_out_of_sight(
        self,
        server: Server,
        major: int,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        caplog.set_level(logging.DEBUG)
        provider = InMemoryTracingProvider
        monkeypatch.setattr(provider, "_storage", {})
        server.major = major
        server.answers("crm.stage.search_read", Refusal(USER, f"No with {KEY}"), [{"id": 1, "name": KEY[:4]}])
        for status in ("error", "success"):
            tool = o.OdooSearchRecords(**CONNECTION, tracing_provider=provider)
            output = await tool(model="crm.stage", fields=["name"]).collect()
            assert output.status.code == status
            [trace] = provider._storage.values()
            provider._storage.clear()
            spans = json.dumps([span.model_dump() for span in trace.values()], default=str)
            shown = (output.model_dump_json(), spans, caplog.text, *capsys.readouterr())
            assert all(KEY not in text for text in shown)
        assert "crm.stage" in spans


# ---------------------------------------------------------------------------
# Version and session
# ---------------------------------------------------------------------------


class TestSession:
    async def test_asks_the_version_without_the_key(self, every: Server) -> None:
        await call(o.OdooListUsers)
        asked = [request for request in every.requests if request.url.path.startswith("/web")]
        assert [request.url.path for request in asked] == (
            ["/web/version"] if every.major >= 19 else ["/web/version", "/web/webclient/version_info"]
        )
        assert all("authorization" not in request.headers and KEY not in str(request.content) for request in asked)

    async def test_is_remembered(self, every: Server, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = [1000.0]
        monkeypatch.setattr(o.time, "monotonic", lambda: clock[0])
        await call(o.OdooListUsers)
        first = len(every.requests)
        await call(o.OdooListUsers)
        assert len(every.requests) == first + 1
        clock[0] += o._SESSION_SECONDS + 1
        await call(o.OdooListUsers)
        assert len(every.requests) == 2 * first + 1
        assert len(o._SESSIONS) == 1

    async def test_is_of_one_key(self, server: Server) -> None:
        await call(o.OdooListUsers)
        assert KEY not in repr(o._SESSIONS)
        server.requests.clear()
        with refuses("Odoo refused the API key", OdooError):
            await call(o.OdooListUsers, {"api_key": "another"})
        assert server.requests[0].url.path == "/web/version"
        assert len(o._SESSIONS) == 1

    @pytest.mark.parametrize("given", ["18.0", "18", "saas~18.2+e", "saas-18.2"])
    async def test_given_version(self, server: Server, given: str) -> None:
        server.major = 18
        await call(o.OdooListUsers, {"server_version": given})
        assert {request.url.path for request in server.requests} == {"/jsonrpc"}

    @pytest.mark.parametrize(
        ("given", "text"), [("15.0", "These tools need version 16 or later"), ("new", "is not an Odoo version")]
    )
    async def test_refused_version(self, server: Server, given: str, text: str) -> None:
        with refuses(text):
            await call(o.OdooListUsers, {"server_version": given})
        assert not server.requests

    async def test_not_odoo(self, server: Server) -> None:
        server.raw = [httpx.Response(200, text="<html>shop</html>"), httpx.Response(200, json=["shop"])]
        with refuses("does not say which version of Odoo it is", OdooError):
            await call(o.OdooListUsers)
        assert len(server.requests) == 2

    async def test_company(self, every: Server) -> None:
        await call(o.OdooListSalesOrders, company_id=2)
        assert every.call("sale.order.search_read").context["allowed_company_ids"] == [2]

    async def test_company_of_the_tool(self, server: Server) -> None:
        await call(o.OdooListSalesOrders, {"company_id": 2})
        assert server.call("sale.order.search_read").context["allowed_company_ids"] == [2]
        await call(o.OdooListSalesOrders, {"company_id": 2}, company_id=2)
        with refuses("only works on company 2, not on company 1"):
            await call(o.OdooListSalesOrders, {"company_id": 2}, company_id=1)

    async def test_company_the_user_does_not_have(self, server: Server) -> None:
        with refuses("does not work in company 9, only in: 1, 2"):
            await call(o.OdooListSalesOrders, company_id=9)
        assert not server.work

    async def test_acts_in_the_company_of_the_record(self, server: Server) -> None:
        server.records("sale.order", {"id": 5, "name": "S5", "state": "draft", "company_id": [2, "Other"]})
        await call(o.OdooConfirmSalesOrder, order_id=5)
        assert server.call("sale.order.action_confirm").context["allowed_company_ids"] == [2, 1]
        await call(o.OdooConfirmSalesOrder, {"company_id": 2}, order_id=5)
        assert server.call("sale.order.action_confirm").context["allowed_company_ids"] == [2]

    async def test_language(self, server: Server) -> None:
        server.answers("res.lang.search_read", [{"id": 1, "code": "es_ES"}, {"id": 2, "code": "fr_FR"}])
        await call(o.OdooListProducts, language="fr_FR")
        assert server.call("product.product.search_read").context["lang"] == "fr_FR"

    async def test_language_that_is_not_installed(self, server: Server) -> None:
        """Odoo would answer in English without a word."""
        server.answers("res.lang.search_read", [{"id": 1, "code": "es_ES"}])
        with refuses("does not have the language 'de_DE', only: es_ES"):
            await call(o.OdooListProducts, language="de_DE")

    async def test_get_server(self, every: Server) -> None:
        every.answers("ir.model.get_available_models", [{"model": "sale.order", "display_name": "Sales Order"}])
        every.answers("res.lang.search_read", [{"id": 1, "code": "es_ES", "name": "Spanish"}])
        every.records("res.company", {"id": 1, "name": "Mine", "currency_id": [1, "EUR"]})
        server = await call(o.OdooGetServer)
        assert server["version"] == f"{every.major}.0-20261215"
        assert server["user"] == {"id": 7, "name": "Bot"}
        assert server["languages"] == {"es_ES": "Spanish"}
        assert server["companies"][0]["currency_id"] == {"id": 1, "name": "EUR"}
        assert server["areas"] == {
            **dict.fromkeys(["contacts", "crm", "invoices", "products", "stock", "purchases", "projects"], False),
            "sales": True,
        }


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def lost(kind: type[httpx.RequestError] = httpx.ReadError) -> httpx.RequestError:
    return kind("connection lost")


async def read() -> Any:
    return await call(o.OdooSearchRecords, model="crm.stage", fields=["name"])


async def write() -> Any:
    return await call(o.OdooCreateRecord, model="crm.stage", values={"name": "New"})


class TestErrors:
    async def ready(self, server: Server) -> None:
        """Sign in and forget how, so that the next answers go to what a tool does."""
        await read()
        server.requests.clear()

    @pytest.mark.parametrize(
        ("refusal", "text"),
        [
            (
                Refusal(ACCESS, "No tiene permisos", 403),
                "The user of the key may not do this (searching crm.stage): No",
            ),
            (Refusal("odoo.exceptions.MissingError", "Gone", 404), "Odoo does not have that record"),
            (Refusal(VALIDATION, "Bad date"), "Odoo refused it (searching crm.stage): Bad date"),
            (Refusal(USER, "Not now"), "Odoo refused it (searching crm.stage): Not now"),
            (Refusal("builtins.ValueError", "Invalid field", 500), "Odoo failed (searching crm.stage): ValueError: In"),
            (Refusal("psycopg2.errors.ReadOnlySqlTransaction", "x", 500), "The API key is read-only"),
        ],
    )
    async def test_refusals(self, every: Server, refusal: Refusal, text: str) -> None:
        every.answers("crm.stage.search_read", refusal)
        with refuses(text, OdooError) as caught:
            await read()
        assert "SECRETS" not in str(caught.value)
        assert caught.value.name == refusal.name
        assert every.names == ["crm.stage.search_read"]

    async def test_a_long_reason_is_cut_and_the_advice_is_not(self, server: Server) -> None:
        server.answers("crm.stage.search_read", Refusal(USER, "word " * 1000))
        with refuses("more characters]", OdooError) as caught:
            await read()
        assert len(str(caught.value)) < 1200

    async def test_refused_key(self, every: Server) -> None:
        await self.ready(every)
        name = "werkzeug.exceptions.Unauthorized" if every.major >= 19 else "odoo.exceptions.AccessDenied"
        every.answers("crm.stage.search_read", Refusal(name, "Invalid apikey", 401))
        assert o._SESSIONS
        text = "Odoo refused the API key. It may have expired" if every.major >= 19 else "Odoo refused the login"
        with refuses(text, OdooError):
            await read()
        assert not o._SESSIONS

    async def test_refused_login(self, server: Server) -> None:
        server.major = 16
        server.answers("authenticate", False)
        with refuses("Odoo refused the login: check username, api_key and database", OdooError):
            await read()

    async def test_wrong_database(self, server: Server) -> None:
        server.major = 16
        refusal = Refusal("psycopg2.OperationalError", 'connection to server at "10.0.0.5", port 5432 failed')
        server.answers("authenticate", refusal)
        with refuses("could not open the database 'prod'", OdooError) as caught:
            await read()
        assert "10.0.0.5" not in str(caught.value)

    async def test_no_database_on_json2(self, server: Server) -> None:
        await self.ready(server)
        server.raw = [httpx.Response(404, text="<h1>Not Found</h1>")]
        with refuses("set database to the right one", OdooError):
            await read()

    async def test_missing_model(self, every: Server) -> None:
        with refuses("This Odoo does not have the model 'fleet.vehicle'. Its app may not be installed", OdooError):
            await call(o.OdooSearchRecords, model="fleet.vehicle", fields=["name"])
        assert not every.work

    @pytest.mark.parametrize("status", [200, 500, 502])
    async def test_not_the_api(self, every: Server, status: int) -> None:
        await self.ready(every)
        every.raw = [httpx.Response(status, text="<html>")] * 3
        with refuses(f"is not Odoo's API (reading the fields of crm.stage, HTTP {status})", OdooError):
            await read()

    @pytest.mark.parametrize("status", [429, 502, 503, 504])
    async def test_reads_are_repeated(self, every: Server, status: int) -> None:
        await self.ready(every)
        every.raw = [httpx.Response(status, headers={"Retry-After": "3"}), httpx.Response(status)]
        assert (await read())["count"] == 0
        assert every.waits == [3, 2]

    async def test_a_long_wait_is_not_waited(self, server: Server) -> None:
        await self.ready(server)
        server.raw = [httpx.Response(429, headers={"Retry-After": "600"})]
        with refuses("Try again in 600 seconds", OdooError):
            await read()
        assert not server.waits

    @pytest.mark.parametrize("kind", [httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError])
    async def test_a_read_survives_a_lost_connection(self, every: Server, kind: type[httpx.RequestError]) -> None:
        await self.ready(every)
        every.raw = [lost(kind), lost(kind)]
        assert (await read())["count"] == 0
        assert every.waits == [1, 2]

    async def test_a_read_gives_up(self, server: Server) -> None:
        await self.ready(server)
        server.raw = [lost()] * 3
        with refuses(f"Could not reach Odoo at {URL} (ReadError: connection lost)", OdooError):
            await read()
        assert len(server.requests) == 3

    @pytest.mark.parametrize(
        ("reply", "maybe"),
        [
            (lost(), True),
            (lost(httpx.ReadTimeout), True),
            (httpx.Response(502), True),
            (httpx.Response(504), True),
            (lost(httpx.ConnectError), False),
            (httpx.Response(429), False),
        ],
        ids=["lost", "timeout", "502", "504", "unreachable", "429"],
    )
    async def test_a_write_is_never_repeated(self, every: Server, reply: Any, maybe: bool) -> None:
        await self.ready(every)
        real = every.handle

        def handle(request: httpx.Request) -> httpx.Response:
            if b'"create"' in request.content or request.url.path.endswith("/create"):
                every.raw = [reply]
            return real(request)

        every.handle = handle
        with pytest.raises(OdooError) as caught:
            await write()
        assert ("It may have been done all the same (creating a record of crm.stage)" in str(caught.value)) is maybe
        assert sum(b"create" in request.content or "create" in request.url.path for request in every.requests) == 1
        assert not every.waits

    async def test_what_was_done_is_not_reported_as_failed(self, every: Server) -> None:
        """The change is made: a failure to read it back must not make anyone repeat it."""
        order = {"id": 5, "name": "S5", "state": "draft", "company_id": [1, "Mine"]}
        every.answers("sale.order.search_read", lambda call: [{**dict.fromkeys(call.args["fields"], False), **order}])

        def confirm(_: Call) -> bool:
            every.answers("sale.order.search_read", Refusal(ACCESS, "Not any more", 403))
            return True

        every.answers("sale.order.action_confirm", confirm)
        order = await call(o.OdooConfirmSalesOrder, order_id=5)
        assert order["id"] == 5
        assert order["note"].startswith("The change was made, but the record could not be read afterwards")

    async def test_a_write_that_does_not_say_what_it_made(self, server: Server) -> None:
        server.answers("crm.stage.create", True)
        with refuses("Odoo did not say which record it made. Look for it before trying again", OdooError):
            await write()

    async def test_other_names_for_the_values_of_a_write(self, server: Server) -> None:
        """Modules that extend create or write name their argument as they like, and JSON-2 goes by name."""
        missing = Refusal("werkzeug.exceptions.UnprocessableEntity", "missing a required argument: 'values'")
        server.answers("crm.stage.create", missing, [9])
        assert (await write())["id"] == 9
        assert server.call("crm.stage.create", 0).args == {"vals_list": [{"name": "New"}]}
        assert server.call("crm.stage.create", 1).args == {"values": [{"name": "New"}]}


# ---------------------------------------------------------------------------
# What the generic tools never open
# ---------------------------------------------------------------------------

#: Every tool that takes a model, with arguments that are fine for an open one.
ANY_MODEL: dict[type[Tool], dict[str, Any]] = {
    o.OdooDescribeModel: {},
    o.OdooSearchRecords: {"fields": ["name"]},
    o.OdooGetRecords: {"record_ids": [1], "fields": ["name"]},
    o.OdooSummarizeRecords: {},
    o.OdooCreateRecord: {"values": {"name": "x"}},
    o.OdooUpdateRecords: {"record_ids": [1], "values": {"name": "x"}},
    o.OdooArchiveRecords: {"record_ids": [1]},
    o.OdooListMessages: {"record_id": 1},
    o.OdooAddNote: {"record_id": 1, "text": "x"},
    o.OdooSendMessage: {"record_id": 1, "text": "x"},
    o.OdooScheduleActivity: {"record_id": 1, "summary": "x", "due_date": "2026-01-02"},
}
CLOSED = [
    "res.users",
    "res.users.apikeys",
    "res.users.settings",
    "res.groups",
    "res.device",
    "res.session",
    "res.config.settings",
    "change.password.wizard",
    "auth.oauth.provider",
    "auth_totp.device",
    "ir.config_parameter",
    "ir.actions.server",
    "ir.cron",
    "ir.model",
    "ir.model.access",
    "ir.rule",
    "ir.attachment",
    "ir.ui.view",
    "base.automation",
    "mail.message",
    "mail.mail",
    "mail.template",
    "discuss.channel",
    "payment.provider",
    "portal.wizard",
    "website",
    "website.page",
    "sql.export",
    "queue.job",
]


async def closed(server: Server, why: str, cls: type[Tool], tool: dict[str, Any] | None = None, **args: Any) -> None:
    """The tool refuses, and has asked Odoo for nothing but the fields of open models."""
    server.calls.clear()
    with refuses(why):
        await call(cls, tool, **args)
    assert not server.work
    asked = {asked.model for asked in server.calls if asked.method == "fields_get"}
    assert not {model for model in asked if o._is_closed(model)}


async def searching(server: Server, text: str, *condition: Any, model: str = "sale.order") -> None:
    for cls, args in ((o.OdooSearchRecords, {"fields": ["name"]}), (o.OdooSummarizeRecords, {})):
        await closed(server, text, cls, model=model, domain=[list(condition)], **args)


class TestBoundary:
    def test_covers_every_tool_that_takes_a_model(self) -> None:
        takes_one = {cls for cls in TOOLS if "model" in cls().params_model.model_fields}
        assert takes_one == set(ANY_MODEL)
        assert takes_one | {o.OdooListModels} == {cls for cls in TOOLS if issubclass(cls, o._AnyModel)}

    @pytest.mark.parametrize("model", CLOSED)
    @pytest.mark.parametrize("cls", ANY_MODEL, ids=lambda cls: cls.__name__)
    async def test_closed_models(self, server: Server, cls: type[Tool], model: str) -> None:
        await closed(server, f"These tools do not open {model!r}", cls, model=model, **ANY_MODEL[cls])
        assert not server.requests

    @pytest.mark.parametrize(
        "model", ["Res.Users", "res.users ", " res.users", "res.partner\n", "res/users", "", "a..b"]
    )
    async def test_not_a_model(self, server: Server, model: str) -> None:
        """What is not a plain name could end up as another address on the server."""
        await closed(server, "is not a model", o.OdooSearchRecords, model=model, fields=["name"])
        assert not server.requests

    async def test_list_models_hides_them(self, server: Server) -> None:
        found = [{"model": model, "display_name": model} for model in ["sale.order", *CLOSED, "crm.lead"]]
        server.answers("ir.model.get_available_models", found)
        listed = await call(o.OdooListModels)
        assert [entry["model"] for entry in listed["items"]] == ["crm.lead", "sale.order"]

    @pytest.mark.parametrize(
        ("path", "text"),
        [
            ("partner_id.user_ids.login", "do not open 'res.users'"),
            ("user_id.login", "do not open 'res.users'"),
            ("user_id.name", "do not open 'res.users'"),
            ("user_id.partner_id.email", "do not open 'res.users'"),
            ("partner_id.parent_id.user_ids.password", "do not open 'res.users'"),
            ("order_line.order_id.user_id.login", "do not open 'res.users'"),
            ("message_ids.body", "do not open 'mail.message'"),
            ("partner_id.group_ids.name", "do not open 'res.groups'"),
            ("access_token", "'access_token' of sale.order is private"),
            ("partner_id.signup_token", "'signup_token' of res.partner is private"),
            ("partner_id.barcode", "'barcode' of res.partner is private"),
            ("name.login", "does not lead to another model"),
            ("partner_id.nope", "res.partner has no field 'nope'"),
            ("partner_id.", "is not a field name"),
            ("partner_id..name", "is not a field name"),
            ("user_id:login", "is not a field name"),
        ],
    )
    async def test_paths(self, every: Server, path: str, text: str) -> None:
        await searching(every, text, path, "=", "x")

    @pytest.mark.parametrize(
        ("operator", "value"),
        [("ilike", "adm"), ("=", "admin"), ("in", ["admin"]), ("not in", [2, "admin"]), ("child_of", 2), (">", 1)],
    )
    async def test_searching_a_closed_model_by_its_name(self, server: Server, operator: str, value: Any) -> None:
        """Odoo looks for a user's name in their login too."""
        await searching(server, "leads to res.users, which is closed", "user_id", operator, value)

    @pytest.mark.parametrize(
        ("operator", "value", "sent"), [("=", 5, 5), ("in", [5, 6], [5, 6]), ("!=", None, False), ("=", False, False)]
    )
    async def test_searching_a_closed_model_by_id(self, server: Server, operator: str, value: Any, sent: Any) -> None:
        domain = [["user_id", operator, value]]
        await call(o.OdooSearchRecords, model="sale.order", fields=["name"], domain=domain)
        assert server.domain("sale.order") == [["user_id", operator, sent]]

    @pytest.mark.parametrize("operator", ["any", "not any", "any!", "not any!", "=?", "inselect", "ANY", ""])
    async def test_operators(self, server: Server, operator: str) -> None:
        """`any` takes a domain of its own, which would go around the paths."""
        await searching(server, "is not an operator", "partner_id", operator, "x")

    @pytest.mark.parametrize("cls", [o.OdooSearchRecords, o.OdooGetRecords], ids=lambda cls: cls.__name__)
    @pytest.mark.parametrize(
        ("field", "text"),
        [
            ("access_token", "is private"),
            ("message_ids", "leads to mail.message, which is closed"),
            ("partner_id.name", "Paths only work in domains"),
            ("user_id.login", "Paths only work in domains"),
            ("password", "is private"),
            ("nope", "has no field"),
        ],
    )
    async def test_fields_to_read(self, server: Server, cls: type[Tool], field: str, text: str) -> None:
        extra = {"record_ids": [1]} if cls is o.OdooGetRecords else {}
        await closed(server, text, cls, model="sale.order", fields=["name", field], **extra)

    @pytest.mark.parametrize(
        ("field", "text"),
        [("barcode", "is private"), ("user_ids", "which is closed"), ("image_1920", "is a file")],
    )
    async def test_fields_of_a_contact(self, server: Server, field: str, text: str) -> None:
        await closed(server, text, o.OdooSearchRecords, model="res.partner", fields=[field])

    @pytest.mark.parametrize(
        "name",
        [
            "password",
            "new_password",
            "smtp_pass",
            "smtp_pwd",
            "client_secret",
            "access_token",
            "l10n_es_sii_tokens",
            "api_key",
            "stripe_secret_key",
            "private_key",
            "openai_apikey",
            "dhl_SitePassword",
            "apiKey",
            "PrivateKey",
            "x_API_KEY",
            "signup_type",
            "pin",
            "totp_secret",
            "oauth_uid",
            "login",
            "login_date",
            "amount_python_compute",
            "fedex_credentials",
        ],
    )
    def test_names_of_secrets(self, name: str) -> None:
        assert o._is_private(name, {})

    @pytest.mark.parametrize("name", ["name", "keyword", "monkey", "shipping", "spin_count", "secretary_id", "compass"])
    def test_names_that_only_look_like_one(self, name: str) -> None:
        assert not o._is_private(name, {})

    @pytest.mark.parametrize(
        ("groups", "private"),
        [
            ("base.group_system", True),
            ("base.group_erp_manager,base.group_system", True),
            ("base.group_system, account.group_account_manager", False),
            ("base.group_user", False),
            ("!base.group_system", False),
            ("", False),
        ],
    )
    def test_fields_for_administrators(self, groups: str, private: bool) -> None:
        assert o._is_private("name", {"groups": groups}) is private

    async def test_describe_hides_them(self, server: Server) -> None:
        described = await call(o.OdooDescribeModel, model="res.partner")
        names = {field["name"] for field in described["items"]}
        assert {"name", "email", "user_ids"} <= names
        assert not names & {"signup_token", "barcode", "image_1920"}
        assert not server.work

    @pytest.mark.parametrize(
        ("order", "text"),
        [
            ("user_id.login", "is not an order"),
            ("access_token", "is private"),
            ("name; drop table res_users", "is not an order"),
            ("(select 1)", "is not an order"),
            ("name desc nulls first", "is not an order"),
            ("nope", "has no field"),
        ],
    )
    async def test_orders(self, server: Server, order: str, text: str) -> None:
        await closed(server, text, o.OdooSearchRecords, model="sale.order", fields=["name"], order=order)

    @pytest.mark.parametrize(
        ("args", "text"),
        [
            ({"group_by": ["access_token"]}, "is private"),
            ({"group_by": ["user_id.login"]}, "is not a field name"),
            ({"group_by": ["date_order"]}, "a date takes one of"),
            ({"group_by": ["date_order:hour"]}, "a date takes one of"),
            ({"group_by": ["partner_id:month"]}, "a date takes one of"),
            ({"group_by": ["order_line"]}, "cannot be grouped by"),
            ({"measures": ["access_token:max"]}, "is private"),
            ({"measures": ["amount_total"]}, "is not a measure"),
            ({"measures": ["amount_total:array_agg"]}, "is not a measure"),
            ({"measures": ["amount_total:sum(password)"]}, "is not a measure"),
            ({"measures": ["name:sum"]}, "is not a measure"),
            ({"group_by": ["state"], "order": "name"}, "has to be one of the measures or groups"),
            ({"group_by": ["state"], "order": "count desc, password"}, "has to be one of the measures or groups"),
        ],
    )
    async def test_summaries(self, server: Server, args: dict[str, Any], text: str) -> None:
        await closed(server, text, o.OdooSummarizeRecords, model="sale.order", **args)

    async def test_summary_by_a_closed_model(self, server: Server) -> None:
        text = "leads to res.groups, which is closed"
        await closed(server, text, o.OdooSummarizeRecords, model="res.partner", group_by=["group_ids"])
        row = {"user_ids": [7, "Bot"], "__count": 3}
        server.answers("project.task.formatted_read_group", [row])
        page = await call(o.OdooSummarizeRecords, model="project.task", group_by=["user_ids"])
        assert page["items"] == [{"user_ids": {"id": 7, "name": "Bot"}, "count": 3}]

    @pytest.mark.parametrize("cls", [o.OdooSearchRecords, o.OdooGetRecords], ids=lambda cls: cls.__name__)
    async def test_names_of_closed_models(self, every: Server, cls: type[Tool]) -> None:
        """Odoo gives the name of what a record leads to, which is not open to these tools."""
        links = {"view_id": [3, "Secret page"], "user_id": [7, "Bot"], "country_id": [68, "Spain"]}
        every.records("res.partner", {"id": 1, **links})
        extra = {"record_ids": [1]} if cls is o.OdooGetRecords else {}
        reading = {"model": "res.partner", "fields": [*links, "parent_id"], **extra}
        [found] = (await call(cls, **reading))["items"]
        user = {"id": 7, "name": "Bot"}
        assert found["view_id"] == {"id": 3, "name": None}
        assert (found["user_id"], found["country_id"]) == (user, {"id": 68, "name": "Spain"})
        assert found["parent_id"] is None
        [found] = (await call(cls, {"models": ["res.partner"]}, **reading))["items"]
        assert (found["user_id"], found["country_id"]) == (user, {"id": 68, "name": None})

    @pytest.mark.parametrize("cls", [o.OdooSearchRecords, o.OdooGetRecords], ids=lambda cls: cls.__name__)
    async def test_names_in_the_properties_of_a_task(self, server: Server, cls: type[Tool]) -> None:
        properties = [
            {"name": "a", "type": "many2one", "comodel": "ir.attachment", "value": [3, "secret.pdf"]},
            {"name": "b", "type": "many2many", "comodel": "ir.attachment", "value": [[3, "secret.pdf"], [4, "x.pdf"]]},
            {"name": "c", "type": "many2one", "comodel": "ir.attachment", "value": False, "default": [3, "secret.pdf"]},
            {"name": "d", "type": "many2one", "comodel": "res.partner", "value": [5, "Acme"]},
            {"name": "e", "type": "char", "value": "text"},
        ]
        server.records("project.task", {"id": 1, "task_properties": properties})
        extra = {"record_ids": [1]} if cls is o.OdooGetRecords else {}
        page = await call(cls, model="project.task", fields=["task_properties"], **extra)
        shown = page["items"][0]["task_properties"]
        assert [entry["value"] for entry in shown] == [[3, None], [[3, None], [4, None]], False, [5, "Acme"], "text"]
        assert shown[2]["default"] == [3, None]

    @pytest.mark.parametrize("major", [18, 19])
    async def test_names_of_closed_models_in_a_summary(self, server: Server, major: int) -> None:
        server.major = major
        row = {"view_id": [3, "Secret page"], "country_id": [68, "Spain"], "__count": 1, "record_count": 1}
        method = "formatted_read_group" if major >= 19 else "read_group"
        server.answers(f"res.partner.{method}", [row, {**row, "view_id": False}])
        grouping = {"model": "res.partner", "group_by": ["view_id", "country_id"]}
        first, second = (await call(o.OdooSummarizeRecords, **grouping))["items"]
        assert first == {"view_id": {"id": 3, "name": None}, "country_id": {"id": 68, "name": "Spain"}, "count": 1}
        assert second["view_id"] is None
        first, _ = (await call(o.OdooSummarizeRecords, {"models": ["res.partner"]}, **grouping))["items"]
        assert first["country_id"] == {"id": 68, "name": None}

    @pytest.mark.parametrize(
        ("values", "text"),
        [
            ({}, "Nothing to write"),
            ({"nope": 1}, "has no field"),
            ({"id": 5}, "cannot be written"),
            ({"create_date": "2026-01-01"}, "cannot be written"),
            ({"signup_token": "x"}, "is private"),
            ({"barcode": "x"}, "is private"),
            ({"image_1920": "eA=="}, "field of type binary"),
            ({"user_ids": [{"login": "x"}]}, "do not open 'res.users'"),
            ({"user_ids": [{"id": 2, "password": "x"}]}, "do not open 'res.users'"),
            ({"message_ids": [{"body": "x"}]}, "do not open 'mail.message'"),
            ({"group_ids": [1]}, "leads to res.groups, which is closed"),
            ({"group_ids": {"add": [1]}}, "leads to res.groups, which is closed"),
            ({"view_id": 1}, "leads to ir.ui.view, which is closed"),
            ({"bank_ids": [{"acc_number": "ES91"}]}, "do not change 'res.partner.bank'"),
            ({"category_id": [[0, 0, {"name": "x"}]]}, "takes ids of res.partner.category"),
            ({"category_id": {"set": [1]}}, "takes a list of ids"),
            ({"category_id": {"add": [True]}}, "takes ids"),
            ({"child_ids": [[2, 5, 0]]}, "takes a list of objects"),
            ({"child_ids": [{"child_ids": [{"name": "x"}]}]}, "Lines inside a line are not supported"),
            ({"child_ids": [{"signup_token": "x"}]}, "is private"),
            ({"child_ids": [{"id": "5"}]}, "has to be a number"),
            ({"country_id": "Spain"}, "takes the id of a record of res.country"),
            ({"country_id": True}, "takes the id of a record of res.country"),
            ({"active": "yes"}, "takes true or false"),
            ({"name": ["x"]}, "takes text"),
            ({"credit_limit": "5"}, "takes a number"),
            ({"date": "01/02/2026"}, "is not a date"),
            ({"type": "boss"}, "They are: contact, invoice"),
        ],
    )
    async def test_values(self, server: Server, values: dict[str, Any], text: str) -> None:
        await closed(server, text, o.OdooCreateRecord, model="res.partner", values=values)
        await closed(server, text, o.OdooUpdateRecords, model="res.partner", record_ids=[1], values=values)

    @pytest.mark.parametrize(
        ("model", "field"),
        [
            ("sale.order", "state"),
            ("account.move", "state"),
            ("account.move", "auto_post"),
            ("account.payment", "state"),
        ],
    )
    async def test_a_status_is_not_a_value(self, server: Server, model: str, field: str) -> None:
        """Confirming and validating have tools of their own. Odoo lets some of these be written."""
        for value in ("posted", "sale", "at_date"):
            values = {field: value}
            await closed(server, "there is a tool for each change", o.OdooCreateRecord, model=model, values=values)
            await closed(
                server,
                "there is a tool for each change",
                o.OdooUpdateRecords,
                model=model,
                record_ids=[1],
                values=values,
            )

    @pytest.mark.parametrize("model", ["res.company", "res.partner.bank", "account.lock_exception"])
    async def test_models_that_are_only_read(self, server: Server, model: str) -> None:
        text = f"These tools do not change {model!r}, only read it"
        await closed(server, text, o.OdooCreateRecord, model=model, values={"name": "x"})
        await closed(server, text, o.OdooUpdateRecords, model=model, record_ids=[1], values={"name": "x"})
        await closed(server, text, o.OdooArchiveRecords, model=model, record_ids=[1])
        await closed(server, text, o.OdooAddNote, model=model, record_id=1, text="x")

    async def test_models_of_the_tool(self, server: Server) -> None:
        tool = {"models": ["sale.order", "sale.order.line"]}
        for cls, args in ANY_MODEL.items():
            await closed(
                server, "only works on these models, not on 'res.partner'", cls, tool, model="res.partner", **args
            )
        reading = {"model": "sale.order", "fields": ["name"]}
        for path in ("partner_id.name", "order_line.product_id.name"):
            text = "only works on these models"
            await closed(server, text, o.OdooSearchRecords, tool, **reading, domain=[[path, "=", "x"]])
        named = [["partner_id", "ilike", "acme"]]
        await closed(server, "closed to this tool", o.OdooSearchRecords, tool, **reading, domain=named)
        await call(o.OdooSearchRecords, tool, **reading, domain=[["order_line.name", "=", "x"], ["partner_id", "=", 5]])
        assert server.names == ["sale.order.search_read"]

    async def test_models_of_the_tool_never_open_a_closed_one(self, server: Server) -> None:
        tool = {"models": ["res.users"]}
        await closed(server, "do not open 'res.users'", o.OdooSearchRecords, tool, model="res.users", fields=["name"])


# ---------------------------------------------------------------------------
# Any model
# ---------------------------------------------------------------------------


class TestSearch:
    async def test_values_shown(self, every: Server) -> None:
        every.user["tz"] = "Europe/Madrid"
        every.records(
            "sale.order",
            {
                "id": 5,
                "name": "S5",
                "date_order": "2026-07-01 22:30:00",
                "partner_id": [3, "Acme"],
                "note": "<p>Uno &amp; dos</p><p>tres<br>cuatro</p><style>p{}</style>"
                "<a href='/my?access_token=abc'>https://x.com/my?access_token=abc&amp;b=1</a>",
                "amount_total": 0.0,
                "order_line": [8, 9],
            },
        )
        fields = ["name", "date_order", "validity_date", "partner_id", "user_id", "note", "amount_total", "order_line"]
        page = await call(o.OdooSearchRecords, model="sale.order", fields=["id", *fields])
        assert page["items"] == [
            {
                "id": 5,
                "name": "S5",
                "date_order": "2026-07-02T00:30:00+02:00",
                "validity_date": None,
                "partner_id": {"id": 3, "name": "Acme"},
                "user_id": None,
                "note": "Uno & dos\ntres\ncuatro\nhttps://x.com/my?access_token=[hidden]&b=1",
                "amount_total": 0.0,
                "order_line": [8, 9],
            }
        ]
        assert every.call("sale.order.search_read").args["fields"] == fields

    async def test_long_text_is_cut(self, server: Server) -> None:
        server.records("crm.stage", {"id": 1, "name": "x" * 6000})
        page = await read()
        assert page["items"][0]["name"] == "x" * 5000 + "... [1000 more characters]"

    async def test_pages(self, every: Server) -> None:
        every.records("crm.stage", *({"id": number, "name": str(number)} for number in range(1, 9)))
        page = await call(o.OdooSearchRecords, model="crm.stage", fields=["name"], limit=3, offset=6)
        assert [item["id"] for item in page["items"]] == [1, 2, 3]
        assert (page["count"], page["has_more"], page["next_offset"]) == (3, True, 9)
        asked = every.call("crm.stage.search_read").args
        assert (asked["limit"], asked["offset"]) == (4, 6)
        page = await call(o.OdooSearchRecords, model="crm.stage", fields=["name"], limit=8)
        assert (page["count"], page["has_more"], page["next_offset"]) == (8, False, None)

    async def test_order(self, server: Server) -> None:
        """Without the id, records that are equal could change place between pages."""
        for order, sent in [("date_order DESC, name", "date_order desc, name asc, id asc"), ("id desc", "id desc")]:
            await call(o.OdooSearchRecords, model="sale.order", fields=["name"], order=order)
            assert server.call("sale.order.search_read").args["order"] == sent

    async def test_archived(self, server: Server) -> None:
        await read()
        assert "active_test" not in server.call("crm.stage.search_read").context
        await call(o.OdooSearchRecords, model="crm.stage", fields=["name"], include_archived=True)
        assert server.call("crm.stage.search_read").context["active_test"] is False

    async def test_domain(self, every: Server) -> None:
        domain = [
            ["state", "=", "sale"],
            "|",
            ["partner_id.country_id.code", "in", ["ES", None]],
            "&",
            "!",
            ["partner_id", "child_of", 3],
            ["amount_total", ">", 10.5],
        ]
        await call(o.OdooSearchRecords, model="sale.order", fields=["name"], domain=domain)
        sent = [["partner_id.country_id.code", "in", ["ES", False]] if term == domain[2] else term for term in domain]
        assert every.domain("sale.order") == sent

    @pytest.mark.parametrize(
        ("domain", "text"),
        [
            (["|", ["name", "=", "x"]], "The domain is incomplete"),
            (["!"], "The domain is incomplete"),
            ([["name", "=", "x"], "&"], "The domain is incomplete"),
            (["or", ["name", "=", "x"]], "'or' is not part of a domain"),
            ([["name", "="]], "it takes [field, operator, value]"),
            ([["name", "in", "x"]], "'in' and 'not in' take a list"),
            ([["name", "=", ["x"]]], "'in' and 'not in' take a list"),
            ([["validity_date", "=", "tomorrow"]], "is not a date"),
            ([["date_order", ">", "tomorrow"]], "is not a date and time"),
        ],
    )
    async def test_broken_domain(self, server: Server, domain: list[Any], text: str) -> None:
        await closed(server, text, o.OdooSearchRecords, model="sale.order", fields=["name"], domain=domain)

    async def test_fields_odoo_cannot_search_by(self, server: Server) -> None:
        """Odoo 17 takes such a condition for true, and answers with every record."""
        for path in ("tax_position", "parent_id.tax_position"):
            await searching(server, "cannot be searched by it", path, "=", "x", model="res.partner")
        text = "cannot be sorted by it"
        await closed(server, text, o.OdooSearchRecords, model="res.partner", fields=["name"], order="tax_position")

    @pytest.mark.parametrize(
        ("operator", "value", "sent"),
        [
            (">=", "2026-07-01", "2026-06-30 22:00:00"),
            ("<", "2026-07-01", "2026-06-30 22:00:00"),
            ("<=", "2026-07-01", "2026-07-01 21:59:59"),
            (">", "2026-07-01", "2026-07-01 21:59:59"),
            (">=", "2026-01-01 10:00", "2026-01-01 09:00:00"),
            (">=", "2026-01-01T10:00:00-05:00", "2026-01-01 15:00:00"),
            (">=", "2026-01-01T10:00:00Z", "2026-01-01 10:00:00"),
        ],
    )
    async def test_times_are_the_users(self, server: Server, operator: str, value: str, sent: str) -> None:
        server.user["tz"] = "Europe/Madrid"
        domain = [["date_order", operator, value]]
        await call(o.OdooSearchRecords, model="sale.order", fields=["name"], domain=domain)
        assert server.domain("sale.order") == [["date_order", operator, sent]]

    async def test_a_time_zone_this_machine_does_not_know(self, server: Server) -> None:
        """Windows has no time zones of its own."""
        server.user["tz"] = "Mars/Olympus"
        server.records("sale.order", {"id": 1, "date_order": "2026-07-01 22:30:00"})
        reading = {"model": "sale.order", "fields": ["date_order"]}
        page = await call(o.OdooSearchRecords, **reading, domain=[["date_order", ">", "2026-01-01T10:00+01:00"]])
        assert page["items"][0]["date_order"] == "2026-07-01T22:30:00+00:00"
        assert server.domain("sale.order") == [["date_order", ">", "2026-01-01 09:00:00"]]
        with refuses("Give a time with its offset, such as 2026-01-31T10:00+01:00, or install the tzdata package"):
            await call(o.OdooSearchRecords, **reading, domain=[["date_order", ">", "2026-01-01 10:00"]])

    async def test_get_records(self, every: Server) -> None:
        every.records("crm.stage", {"id": 1, "name": "New"}, {"id": 3, "name": "Won"})
        found = await call(o.OdooGetRecords, model="crm.stage", record_ids=[3, 2, 1, 3], fields=["name"])
        assert found == {
            "items": [{"id": 3, "name": "Won"}, {"id": 1, "name": "New"}],
            "count": 2,
            "not_found": [2],
        }
        asked = every.call("crm.stage.search_read")
        assert asked.args["domain"] == [["id", "in", [3, 2, 1, 3]]]
        assert asked.context["active_test"] is False

    async def test_list_models(self, server: Server) -> None:
        found = [{"model": f"x.{letter}", "display_name": f"Thing {letter}"} for letter in "cab"]
        server.answers("ir.model.get_available_models", [*found, {"model": "crm.lead", "display_name": "Lead"}])
        page = await call(o.OdooListModels, search="thing", limit=2)
        assert page["items"] == [{"model": "x.a", "title": "Thing a"}, {"model": "x.b", "title": "Thing b"}]
        assert page["next_offset"] == 2
        assert (await call(o.OdooListModels, search="CRM."))["items"] == [{"model": "crm.lead", "title": "Lead"}]

    async def test_describe_model(self, server: Server) -> None:
        described = await call(o.OdooDescribeModel, model="res.partner", search="type")
        options = {"contact": "Contact", "invoice": "Invoice Address"}
        assert described["items"] == [{"name": "type", "title": "Type", "type": "selection", "options": options}]
        described = await call(o.OdooDescribeModel, model="sale.order", search="invoice_")
        assert described["items"] == [
            {
                "name": "invoice_ids",
                "title": "Invoice Ids",
                "type": "many2many",
                "model": "account.move",
                "writable": False,
            },
            {
                "name": "invoice_status",
                "title": "Invoice Status",
                "type": "selection",
                "options": {},
                "writable": False,
            },
        ]
        assert (await call(o.OdooDescribeModel, model="sale.order", search="invoice_", writable_only=True))[
            "count"
        ] == 0
        assert not server.work


class TestSummary:
    async def test_json2(self, server: Server) -> None:
        server.user["tz"] = "Europe/Madrid"
        row = {
            "date_order:month": ["2026-06-30 22:00:00", "July 2026"],
            "partner_id": [3, "Acme"],
            "amount_total:sum": 12.5,
            "__count": 2,
            "__extra_domain": [],
        }
        server.answers("sale.order.formatted_read_group", [row, row])
        page = await call(
            o.OdooSummarizeRecords,
            model="sale.order",
            domain=[["state", "=", "sale"]],
            group_by=["date_order:month", "partner_id"],
            measures=["amount_total:sum"],
            order="amount_total:sum desc",
            limit=1,
        )
        assert page["items"] == [
            {
                "date_order:month": "2026-07-01",
                "partner_id": {"id": 3, "name": "Acme"},
                "count": 2,
                "amount_total:sum": 12.5,
            }
        ]
        assert page["next_offset"] == 1
        assert server.call("sale.order.formatted_read_group").args == {
            "domain": [["state", "=", "sale"]],
            "groupby": ["date_order:month", "partner_id"],
            "aggregates": ["amount_total:sum", "__count"],
            "order": "amount_total:sum desc",
            "offset": 0,
            "limit": 2,
        }

    async def test_rpc(self, server: Server) -> None:
        server.major = 17
        server.user["tz"] = "Europe/Madrid"
        row = {
            "date_order:month": "julio 2026",
            "__range": {"date_order:month": {"from": "2026-06-30 22:00:00", "to": "2026-07-31 22:00:00"}},
            "amount_total__sum": False,
            "record_count": 2,
            "__domain": [],
        }
        server.answers("sale.order.read_group", [row, {**row, "date_order:month": False}])
        page = await call(
            o.OdooSummarizeRecords,
            model="sale.order",
            group_by=["date_order:month"],
            measures=["amount_total:sum"],
            order="count desc",
        )
        assert page["items"][0] == {"date_order:month": "2026-07-01", "count": 2, "amount_total:sum": None}
        assert page["items"][1]["date_order:month"] is None
        assert server.call("sale.order.read_group").args == {
            "domain": [],
            "fields": ["record_count:count(id)", "amount_total__sum:sum(amount_total)"],
            "groupby": ["date_order:month"],
            "orderby": "record_count desc",
            "lazy": False,
            "offset": 0,
            "limit": 51,
        }

    async def test_total(self, every: Server) -> None:
        json2 = every.major >= 19
        method = "formatted_read_group" if json2 else "read_group"
        every.answers(f"sale.order.{method}", [{"__count" if json2 else "record_count": 7}])
        assert await call(o.OdooSummarizeRecords, model="sale.order") == {"count": 7}
        assert "limit" not in every.call(f"sale.order.{method}").args


class TestWrite:
    async def test_create(self, every: Server) -> None:
        every.user["tz"] = "Europe/Madrid"
        every.records("res.partner", {"id": 501, "display_name": "Acme"})
        made = await call(
            o.OdooCreateRecord,
            model="res.partner",
            values={
                "name": "Acme",
                "active": True,
                "credit_limit": 5,
                "country_id": 68,
                "user_id": 7,
                "comment": "1 < 2\nno\n\nsí",
                "date": "2026-01-02",
                "ref": None,
                "type": "invoice",
                "category_id": [1, 2],
                "child_ids": [{"name": "Ana"}, {"id": 9, "function": "CTO"}],
            },
        )
        assert made == {"id": 501, "display_name": "Acme"}
        assert every.created("res.partner") == {
            "name": "Acme",
            "active": True,
            "credit_limit": 5,
            "country_id": 68,
            "user_id": 7,
            "comment": "<p>1 &lt; 2<br>no</p><p>sí</p>",
            "date": "2026-01-02",
            "ref": False,
            "type": "invoice",
            "category_id": [[6, 0, [1, 2]]],
            "child_ids": [[0, 0, {"name": "Ana"}], [1, 9, {"function": "CTO"}]],
        }

    async def test_times_are_stored_in_utc(self, server: Server) -> None:
        server.user["tz"] = "Europe/Madrid"
        await call(o.OdooCreateRecord, model="sale.order", values={"date_order": "2026-07-01 10:00"})
        assert server.created("sale.order") == {"date_order": "2026-07-01 08:00:00"}

    async def test_update(self, every: Server) -> None:
        every.records("res.partner", {"id": 1}, {"id": 2})
        values = {"category_id": {"add": [4], "remove": [5]}, "name": "x"}
        updated = await call(o.OdooUpdateRecords, model="res.partner", record_ids=[1, 2], values=values)
        assert updated == {"model": "res.partner", "updated": [1, 2], "fields": ["category_id", "name"]}
        assert every.call("res.partner.write").ids == [1, 2]
        assert every.written("res.partner") == {"category_id": [[4, 4, 0], [3, 5, 0]], "name": "x"}

    async def test_update_of_a_record_that_is_not_there(self, server: Server) -> None:
        server.records("res.partner", {"id": 1})
        with refuses("Nothing was changed. res.partner has no record 2 the user can see", OdooError):
            await call(o.OdooUpdateRecords, model="res.partner", record_ids=[1, 2], values={"name": "x"})
        assert "res.partner.write" not in server.names

    @pytest.mark.parametrize(
        ("cls", "args", "method"),
        [
            (o.OdooUpdateRecords, {"values": {"name": "x"}}, "write"),
            (o.OdooArchiveRecords, {}, "action_archive"),
        ],
        ids=["update", "archive"],
    )
    async def test_changes_are_made_in_the_company_of_the_records(
        self, every: Server, cls: type[Tool], args: dict[str, Any], method: str
    ) -> None:
        """Odoo keeps the cost of a product, for example, apart for each company."""
        changing = {"model": "product.product", "record_ids": [1, 2], **args}
        two, shared = [2, "Other"], False
        every.records("product.product", {"id": 1, "company_id": two}, {"id": 2, "company_id": two})
        await call(cls, **changing)
        assert every.call(f"product.product.{method}").context["allowed_company_ids"] == [2, 1]

        every.records("product.product", {"id": 1, "company_id": [1, "Mine"]}, {"id": 2, "company_id": shared})
        await call(cls, **changing)
        assert every.call(f"product.product.{method}").context["allowed_company_ids"] == [1, 2]

        every.calls.clear()
        every.records("product.product", {"id": 1, "company_id": two}, {"id": 2, "company_id": shared})
        with refuses("Nothing was changed. These records belong to different companies (1, 2)"):
            await call(cls, **changing)
        assert every.names == ["product.product.search_read"]
        # What the tool or the call say goes first.
        await call(cls, {"company_id": 2}, **changing)
        assert every.call(f"product.product.{method}").context["allowed_company_ids"] == [2]

    async def test_changes_to_a_model_without_companies(self, server: Server) -> None:
        server.records("crm.stage", {"id": 1})
        await call(o.OdooUpdateRecords, model="crm.stage", record_ids=[1], values={"name": "x"})
        assert "allowed_company_ids" not in server.call("crm.stage.write").context

    @pytest.mark.parametrize(
        ("cls", "model", "args", "method"),
        [
            (o.OdooUpdateContact, "res.partner", {"contact_id": 5, "name": "x"}, "write"),
            (o.OdooUpdateOpportunity, "crm.lead", {"opportunity_id": 5, "name": "x"}, "write"),
            (o.OdooCloseOpportunity, "crm.lead", {"opportunity_id": 5, "outcome": "won"}, "action_set_won"),
            (o.OdooUpdateProduct, "product.product", {"product_id": 5, "cost": 9}, "write"),
            (o.OdooUpdateTask, "project.task", {"task_id": 5, "name": "x"}, "write"),
        ],
        ids=lambda value: value.__name__ if isinstance(value, type) else "",
    )
    async def test_named_changes_are_made_in_the_company_of_the_record(
        self, server: Server, cls: type[Tool], model: str, args: dict[str, Any], method: str
    ) -> None:
        server.records(model, {"id": 5, "company_id": [2, "Other"]})
        await call(cls, **args)
        assert server.call(f"{model}.{method}").context["allowed_company_ids"] == [2, 1]
        # And read again there, or the answer would show the cost of the other company.
        assert server.call(f"{model}.search_read").context["allowed_company_ids"] == [2, 1]

    async def test_fields_writable_in_some_status(self, server: Server) -> None:
        """Until 16 a read-only field can be writable while the document is a draft."""
        server.major = 16
        field = {"type": "date", "string": "Due", "readonly": True, "states": {"draft": [["readonly", False]]}}
        server.answers("sale.order.fields_get", {**fields_of("sale.order", 16), "due": field})
        await call(o.OdooCreateRecord, model="sale.order", values={"due": "2026-01-02"})
        assert server.created("sale.order") == {"due": "2026-01-02"}

    @pytest.mark.parametrize(("restore", "method"), [(False, "action_archive"), (True, "action_unarchive")])
    async def test_archive(self, every: Server, restore: bool, method: str) -> None:
        every.records("res.partner", {"id": 1})
        done = await call(o.OdooArchiveRecords, model="res.partner", record_ids=[1], restore=restore)
        assert done == {"model": "res.partner", "restored" if restore else "archived": [1]}
        assert every.names == ["res.partner.search_read", f"res.partner.{method}"]
        assert every.calls[-1].ids == [1]

    async def test_archive_what_cannot_be(self, server: Server) -> None:
        text = "The records of crm.stage cannot be archived"
        await closed(server, text, o.OdooArchiveRecords, model="crm.stage", record_ids=[1])


# ---------------------------------------------------------------------------
# Contacts and CRM
# ---------------------------------------------------------------------------


class TestContacts:
    async def test_list(self, every: Server) -> None:
        await call(o.OdooListContacts, search=" acme ", role="customer", companies_only=True, user_id=7)
        # Searching 17 by display_name would find every contact.
        name = "complete_name" if every.major >= 17 else "display_name"
        assert every.domain("res.partner") == [
            "|",
            "|",
            "|",
            [name, "ilike", "acme"],
            ["email", "ilike", "acme"],
            ["phone", "ilike", "acme"],
            ["ref", "ilike", "acme"],
            ["customer_rank", ">", 0],
            ["is_company", "=", True],
            ["user_id", "=", 7],
        ]
        assert ("mobile" in every.call("res.partner.search_read").args["fields"]) is (every.major < 19)

    @pytest.mark.parametrize("vat", ["ESB12345674", "B12345674", "es b-12.345.674"])
    async def test_tax_id_with_or_without_country(self, server: Server, vat: str) -> None:
        await call(o.OdooListContacts, vat=vat)
        [[field, operator, value]] = server.domain("res.partner")
        assert (field, operator, value.upper()) == ("vat", "ilike", "B12345674")

    async def test_the_tax_id_of_a_person_is_hidden(self, server: Server) -> None:
        server.records(
            "res.partner",
            {"id": 1, "is_company": True, "vat": "ESB12345674"},
            {"id": 2, "is_company": False, "vat": "B1"},
            {"id": 3, "is_company": True, "vat": "ES12345678Z"},
            {"id": 4, "is_company": True, "vat": "x1234567l"},
            {"id": 5, "is_company": False},
        )
        hidden = "hidden: it is the id of a person, ask with include_personal_tax_ids"
        page = await call(o.OdooListContacts)
        assert [item["vat"] for item in page["items"]] == ["ESB12345674", hidden, hidden, hidden, None]
        page = await call(o.OdooListContacts, include_personal_tax_ids=True)
        assert [item["vat"] for item in page["items"]] == ["ESB12345674", "B1", "ES12345678Z", "x1234567l", None]

    async def test_tags_come_with_their_names(self, server: Server) -> None:
        server.records("res.partner", {"id": 1, "category_id": [4, 5]}, {"id": 2, "category_id": [5]})
        server.records("res.partner.category", {"id": 5, "display_name": "VIP"}, {"id": 4, "display_name": "New"})
        page = await call(o.OdooListContacts)
        assert page["items"][0]["category_id"] == [{"id": 4, "name": "New"}, {"id": 5, "name": "VIP"}]
        assert server.domain("res.partner.category") == [["id", "in", [4, 5]]]

    async def test_names_the_user_may_not_read(self, server: Server) -> None:
        server.records("res.partner", {"id": 1, "category_id": [4]})
        server.answers("res.partner.category.search_read", Refusal(ACCESS, "No", 403))
        assert (await call(o.OdooListContacts))["items"][0]["category_id"] == [{"id": 4, "name": None}]
        server.answers("res.partner.category.search_read", Refusal(USER, "Broken"))
        with refuses("Broken", OdooError):
            await call(o.OdooListContacts)

    async def test_create(self, every: Server) -> None:
        every.answers("res.country.search_read", [{"id": 68, "name": "Spain"}])
        states = [{"id": 1, "name": "Las Palmas", "code": "GC"}, {"id": 2, "name": "Palma", "code": "PM"}]
        every.answers("res.country.state.search_read", states)
        await call(
            o.OdooCreateContact,
            name="Acme",
            is_company=True,
            vat="ESB12345674",
            mobile="600",
            country_code="es",
            state="palma",
            tag_ids=[4],
            notes="a <b>",
            company_id=2,
        )
        assert every.created("res.partner") == {
            "name": "Acme",
            "is_company": True,
            "vat": "ESB12345674",
            # Odoo joined the two phones in version 19.
            "phone" if every.major >= 19 else "mobile": "600",
            "country_id": 68,
            "state_id": 2,
            "category_id": [[6, 0, [4]]],
            "comment": "<p>a &lt;b&gt;</p>",
            "company_id": 2,
        }

    async def test_create_tells_the_ones_there_were(self, server: Server) -> None:
        server.records("res.partner", {"id": 3, "display_name": "Acme SL", "email": "a@example.com"})
        made = await call(o.OdooCreateContact, name="Acme", is_company=True, vat="ESB12345674", email="a@example.com")
        assert made["already_there"] == [{"id": 3, "display_name": "Acme SL", "email": "a@example.com"}]
        assert server.domain("res.partner", 0) == [
            "|",
            ["vat", "ilike", "B12345674"],
            ["email", "=ilike", "a@example.com"],
        ]

    async def test_a_second_phone_that_does_not_exist(self, server: Server) -> None:
        with refuses("This Odoo has no 'mobile' in res.partner"):
            await call(o.OdooCreateContact, name="Ana", is_company=False, phone="1", mobile="2")
        assert not server.work

    @pytest.mark.parametrize(
        ("args", "countries", "states", "text"),
        [
            ({"state": "Madrid"}, [], [], "Give country_code along with state"),
            ({"country_code": "Spain"}, [], [], "'Spain' is not the code of a country"),
            ({"country_code": "ES", "state": "Nowhere"}, [{"id": 68, "name": "Spain"}], [], "Close to it: none"),
        ],
    )
    async def test_place(self, server: Server, args: Any, countries: Any, states: Any, text: str) -> None:
        server.answers("res.country.search_read", countries)
        server.answers("res.country.state.search_read", states)
        with refuses(text):
            await call(o.OdooUpdateContact, contact_id=1, **args)
        assert "res.partner.write" not in server.names

    async def test_update(self, every: Server) -> None:
        every.records("res.partner", {"id": 3, "name": "Acme", "is_company": False, "vat": "12345678Z"})
        contact = await call(o.OdooUpdateContact, contact_id=3, job_title="CTO", tag_ids=[])
        assert contact["vat"].startswith("hidden")
        assert every.call("res.partner.write").ids == [3]
        assert every.written("res.partner") == {"function": "CTO", "category_id": [[6, 0, []]]}

    async def test_the_people_of_a_company_share_its_tax_id(self, server: Server) -> None:
        """Odoo would change the company's."""
        text = "The people of a company share its tax id"
        with refuses(text):
            await call(o.OdooCreateContact, name="Ana", is_company=False, company_contact_id=3, vat="12345678Z")
        server.records("res.partner", {"id": 5, "parent_id": [3, "Acme"], "is_company": False})
        with refuses(text):
            await call(o.OdooUpdateContact, contact_id=5, vat="12345678Z")
        server.records("res.partner", {"id": 5, "parent_id": False, "is_company": False})
        with refuses(text):
            await call(o.OdooUpdateContact, contact_id=5, vat="12345678Z", company_contact_id=3)
        assert not {"res.partner.write", "res.partner.create"} & set(server.names)
        server.records("res.partner", {"id": 5, "parent_id": [3, "Acme"], "is_company": True})
        await call(o.OdooUpdateContact, contact_id=5, vat="ESB12345674")

    async def test_nothing_to_change(self, server: Server) -> None:
        for cls, name in [
            (o.OdooUpdateContact, "contact_id"),
            (o.OdooUpdateOpportunity, "opportunity_id"),
            (o.OdooUpdateQuotation, "order_id"),
            (o.OdooUpdateProduct, "product_id"),
            (o.OdooUpdateTask, "task_id"),
        ]:
            with refuses("Nothing to change"):
                await call(cls, **{name: 1})
        assert not server.requests

    async def test_who_is_not_there(self, server: Server) -> None:
        with refuses("Odoo does not have contact 9, or the user of the key cannot see it", OdooError):
            await call(o.OdooUpdateContact, contact_id=9, name="x")
        assert server.names == ["res.partner.search_read"]

    async def test_list_users(self, server: Server) -> None:
        server.answers("res.users.search_read", [{"id": 7, "name": "Bot"}])
        assert (await call(o.OdooListUsers, name="bo"))["items"] == [{"id": 7, "name": "Bot"}]
        asked = server.call("res.users.search_read").args
        assert asked["fields"] == ["name"]
        assert asked["domain"] == [["share", "=", False], ["name", "ilike", "bo"]]


class TestCrm:
    @pytest.mark.parametrize(
        ("status", "domain"),
        [
            ("open", [["active", "=", True], "|", ["stage_id", "=", False], ["stage_id.is_won", "=", False]]),
            ("won", [["active", "=", True], ["stage_id.is_won", "=", True]]),
            ("lost", [["active", "=", False], ["probability", "=", 0]]),
            ("all", []),
        ],
    )
    async def test_list(self, server: Server, status: str, domain: list[Any]) -> None:
        await call(o.OdooListOpportunities, status=status, kind="lead", partner_id=3, closing_to="2026-02-01")
        asked = server.call("crm.lead.search_read")
        filters = [["type", "=", "lead"], ["partner_id", "child_of", 3], ["date_deadline", "<=", "2026-02-01"]]
        assert asked.args["domain"] == [*domain, *filters]
        assert asked.context["active_test"] is False

    async def test_days_are_the_users(self, server: Server) -> None:
        server.user["tz"] = "Europe/Madrid"
        await call(o.OdooListOpportunities, status="all", created_from="2026-01-01", created_to="2026-01-01")
        assert server.domain("crm.lead") == [
            ["create_date", ">=", "2025-12-31 23:00:00"],
            ["create_date", "<=", "2026-01-01 22:59:59"],
        ]
        with refuses("The dates are the wrong way round"):
            await call(o.OdooListOpportunities, created_from="2026-01-02", created_to="2026-01-01")

    async def test_create(self, every: Server) -> None:
        every.records("crm.lead", {"id": 501, "name": "Web"})
        await call(
            o.OdooCreateOpportunity,
            name="Web",
            company_name="Acme",
            email="a@example.com",
            closing_date="2026-02-01",
            priority=0,
            notes="x",
        )
        assert every.created("crm.lead") == {
            "name": "Web",
            "type": "opportunity",
            "partner_name": "Acme",
            "email_from": "a@example.com",
            "date_deadline": "2026-02-01",
            "priority": "0",
            "description": "<p>x</p>",
        }

    async def test_update(self, server: Server) -> None:
        server.records("crm.lead", {"id": 5, "type": "lead"})
        await call(o.OdooUpdateOpportunity, opportunity_id=5, make_opportunity=True, stage_id=2, probability=0)
        assert server.names[1:3] == ["crm.lead.convert_opportunity", "crm.lead.write"]
        assert server.call("crm.lead.convert_opportunity").args == {"partner": False}
        assert server.written("crm.lead") == {"stage_id": 2, "probability": 0}
        server.calls.clear()
        await call(o.OdooUpdateOpportunity, opportunity_id=5, make_opportunity=True)
        assert "crm.lead.write" not in server.names
        server.answers("crm.lead.write", Refusal(USER, "Wrong stage"))
        with refuses("The lead is an opportunity now, but nothing else of it was changed. Odoo refused it", OdooError):
            await call(o.OdooUpdateOpportunity, opportunity_id=5, make_opportunity=True, stage_id=2)

    @pytest.mark.parametrize(
        ("args", "method", "sent"),
        [
            ({"outcome": "won"}, "action_set_won", {}),
            ({"outcome": "lost", "lost_reason_id": 4}, "action_set_lost", {"lost_reason_id": 4}),
            ({"outcome": "lost"}, "action_set_lost", {}),
            ({"outcome": "reopen"}, "action_unarchive", {}),
        ],
    )
    async def test_close(self, every: Server, args: dict[str, Any], method: str, sent: dict[str, Any]) -> None:
        every.records("crm.lead", {"id": 5})
        await call(o.OdooCloseOpportunity, opportunity_id=5, **args)
        assert every.names == ["crm.lead.search_read", f"crm.lead.{method}", "crm.lead.search_read"]
        asked = every.call(f"crm.lead.{method}")
        assert (asked.ids, asked.args) == ([5], sent)

    async def test_only_a_lost_one_has_a_reason(self, server: Server) -> None:
        with refuses("lost_reason_id only goes with outcome 'lost'"):
            await call(o.OdooCloseOpportunity, opportunity_id=5, outcome="won", lost_reason_id=4)
        assert not server.requests


# ---------------------------------------------------------------------------
# Sales
# ---------------------------------------------------------------------------


def order(**changes: Any) -> dict[str, Any]:
    return {"id": 5, "name": "S5", "state": "draft", "partner_id": [3, "Acme"], "company_id": [1, "Mine"], **changes}


class TestSales:
    @pytest.mark.parametrize(
        ("args", "domain"),
        [
            ({"status": "quotation"}, [["state", "in", ["draft", "sent"]]]),
            ({"status": "confirmed", "user_id": 7}, [["state", "in", ["sale", "done"]], ["user_id", "=", 7]]),
            ({"to_invoice": True}, [["invoice_status", "=", "to invoice"]]),
            (
                {"search": "S5"},
                ["|", "|", *([field, "ilike", "S5"] for field in ("name", "client_order_ref", "partner_id"))],
            ),
            ({"date_from": "2026-01-01"}, [["date_order", ">=", "2026-01-01 00:00:00"]]),
        ],
    )
    async def test_list(self, server: Server, args: dict[str, Any], domain: list[Any]) -> None:
        await call(o.OdooListSalesOrders, **args)
        assert server.domain("sale.order") == domain
        assert server.call("sale.order.search_read").args["order"] == "date_order desc, id desc"

    async def test_get(self, every: Server) -> None:
        old = every.major < 19
        every.records("sale.order", order(invoice_ids=[9]))
        every.records("account.move", {"id": 9, "display_name": "INV/9"})
        line = {"id": 1, "name": "Chair", "tax_id" if old else "tax_ids": [2]}
        every.records("sale.order.line", {**line, "product_uom" if old else "product_uom_id": [1, "Units"]})
        every.records("account.tax", {"id": 2, "display_name": "21%"})
        found = await call(o.OdooGetSalesOrder, order_id=5)
        assert found["invoice_ids"] == [{"id": 9, "name": "INV/9"}]
        # The same names in every version.
        assert found["lines"][0]["tax_ids"] == [{"id": 2, "name": "21%"}]
        assert found["lines"][0]["product_uom_id"] == {"id": 1, "name": "Units"}
        assert every.domain("sale.order.line") == [["order_id", "=", 5]]

    async def test_too_many_lines(self, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(o, "_MAX_LINES", 2)
        server.records("sale.order", order())
        server.records("sale.order.line", {"id": 1}, {"id": 2}, {"id": 3})
        found = await call(o.OdooGetSalesOrder, order_id=5)
        assert (len(found["lines"]), found["more_lines"]) == (2, True)

    async def test_create(self, every: Server) -> None:
        every.records("sale.order", order(id=501))
        lines = [{"product_id": 8, "quantity": 2, "discount": 10}, {"product_id": 9, "price_unit": 0, "tax_ids": []}]
        made = await call(o.OdooCreateQuotation, partner_id=3, lines=lines, validity_date="2026-02-01", note="x")
        assert made["name"] == "S5"
        taxes = "tax_id" if every.major < 19 else "tax_ids"
        assert every.created("sale.order") == {
            "partner_id": 3,
            "validity_date": "2026-02-01",
            "note": "<p>x</p>",
            "order_line": [
                [0, 0, {"product_id": 8, "product_uom_qty": 2, "discount": 10}],
                [0, 0, {"product_id": 9, "product_uom_qty": 1, "price_unit": 0, taxes: [[6, 0, []]]}],
            ],
        }

    async def test_update(self, server: Server) -> None:
        server.records("sale.order", order(state="sent", company_id=[2, "Other"]))
        server.records("sale.order.line", {"id": 1}, {"id": 2})
        await call(
            o.OdooUpdateQuotation,
            order_id=5,
            change_lines=[{"line_id": 1, "quantity": 0}],
            remove_line_ids=[2],
            add_lines=[{"product_id": 8}],
            client_order_ref="PO",
        )
        assert server.written("sale.order") == {
            "client_order_ref": "PO",
            "order_line": [
                [1, 1, {"product_uom_qty": 0}],
                [2, 2, 0],
                [0, 0, {"product_id": 8, "product_uom_qty": 1}],
            ],
        }
        assert server.call("sale.order.write").context["allowed_company_ids"] == [2, 1]

    async def test_update_past_the_lines_that_are_shown(self, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(o, "_MAX_LINES", 2)
        server.records("sale.order", order())

        def lines(call: Call) -> list[dict[str, Any]]:
            wanted = [number for name, _, ids in call.args["domain"] if name == "id" for number in ids]
            found = [{**dict.fromkeys(call.args["fields"], False), "id": number} for number in range(1, 6)]
            return [line for line in found if not wanted or line["id"] in wanted][: call.args["limit"]]

        server.answers("sale.order.line.search_read", lines)
        await call(o.OdooUpdateQuotation, order_id=5, change_lines=[{"line_id": 4, "quantity": 3}], remove_line_ids=[5])
        assert server.domain("sale.order.line", 0) == [["order_id", "=", 5], ["id", "in", [4, 5]]]
        assert server.written("sale.order") == {"order_line": [[1, 4, {"product_uom_qty": 3}], [2, 5, 0]]}

    @pytest.mark.parametrize(
        ("state", "args", "text"),
        [
            ("sale", {"client_order_ref": "x"}, "S5 is not a quotation any more: its status is 'sale'"),
            ("draft", {"remove_line_ids": [9]}, "S5 has no line 9"),
            ("draft", {"change_lines": [{"line_id": 9, "quantity": 1}]}, "S5 has no line 9"),
            ("draft", {"change_lines": [{"line_id": 1}]}, "Nothing to change in line 1"),
            (
                "draft",
                {"change_lines": [{"line_id": 1, "quantity": 1}], "remove_line_ids": [1]},
                "S5 has a line given twice",
            ),
        ],
    )
    async def test_refused_update(self, server: Server, state: str, args: dict[str, Any], text: str) -> None:
        server.records("sale.order", order(state=state))
        server.records("sale.order.line", {"id": 1})
        with refuses(text):
            await call(o.OdooUpdateQuotation, order_id=5, **args)
        assert "sale.order.write" not in server.names

    async def test_confirm(self, every: Server) -> None:
        every.records("sale.order", order(state="sent"))
        await call(o.OdooConfirmSalesOrder, order_id=5)
        asked = every.call("sale.order.action_confirm")
        assert (asked.ids, asked.args) == ([5], {})
        # With this one Odoo emails the customer.
        assert "send_email" not in asked.context

    @pytest.mark.parametrize("state", ["sale", "done", "cancel"])
    async def test_confirm_only_a_quotation(self, every: Server, state: str) -> None:
        """Odoo 16 confirms again what was confirmed."""
        every.records("sale.order", order(state=state))
        with refuses(f"S5 is not a quotation: its status is {state!r}"):
            await call(o.OdooConfirmSalesOrder, order_id=5)
        assert every.names == ["sale.order.search_read"]

    async def test_cancel(self, every: Server) -> None:
        every.answers(
            "sale.order.search_read",
            lambda call: [{**dict.fromkeys(call.args["fields"], False), **order(state=state.pop(0))}],
        )
        state = ["sale", "cancel"]
        assert (await call(o.OdooCancelSalesOrder, order_id=5))["state"] == "cancel"
        # Without it Odoo 18 and earlier open a form and cancel nothing.
        assert every.call("sale.order.action_cancel").context["disable_cancel_warning"] is True
        state = ["sale", "sale"]
        with refuses("Odoo did not cancel S5: its status is 'sale'", OdooError):
            await call(o.OdooCancelSalesOrder, order_id=5)
        state = ["cancel"]
        with refuses("S5 is already cancelled"):
            await call(o.OdooCancelSalesOrder, order_id=5)

    async def test_invoice(self, every: Server) -> None:
        ready = order(state="sale", invoice_status="to invoice", invoice_ids=[9])
        every.records("sale.order", ready)
        every.records("account.move", {"id": 10, "name": "/", "state": "draft", "move_type": "out_invoice"})

        def invoice(_: Call) -> bool:
            every.records("sale.order", {**ready, "invoice_ids": [9, 10]})
            return True

        every.answers("sale.advance.payment.inv.create_invoices", invoice)
        made = await call(o.OdooInvoiceSalesOrder, order_id=5)
        assert (made["id"], made["state"]) == (10, "draft")
        assert every.created("sale.advance.payment.inv") == {"advance_payment_method": "delivered"}
        asked = every.call("sale.advance.payment.inv.create_invoices")
        assert asked.ids == [501]
        for context in (asked.context, every.call("sale.advance.payment.inv.create").context):
            assert (context["active_model"], context["active_ids"]) == ("sale.order", [5])

    @pytest.mark.parametrize(
        ("changes", "text"),
        [
            ({"state": "draft"}, "S5 is not confirmed"),
            ({"state": "sale", "invoice_status": "no"}, "S5 has nothing to invoice now"),
        ],
    )
    async def test_nothing_to_invoice(self, server: Server, changes: dict[str, Any], text: str) -> None:
        server.records("sale.order", order(**changes))
        with refuses(text):
            await call(o.OdooInvoiceSalesOrder, order_id=5)
        assert set(server.names) <= {"sale.order.search_read"}

    async def test_invoice_that_is_not_seen(self, server: Server) -> None:
        ready = order(state="sale", invoice_status="to invoice", invoice_ids=[9])
        server.records("sale.order", ready)
        with refuses("Odoo made no new invoice for S5", OdooError):
            await call(o.OdooInvoiceSalesOrder, order_id=5)
        fields = fields_of("sale.order", 20)
        del fields["invoice_ids"]  # who sells may not see invoices
        server.answers("sale.order.fields_get", fields)
        done = await call(o.OdooInvoiceSalesOrder, order_id=5)
        assert done == {"id": 5, "note": "The invoice was made, but this user cannot see it."}

    async def test_send(self, every: Server) -> None:
        every.records("sale.order", order())
        every.records("res.partner", {"id": 3, "email": "a@example.com"})
        form = {"default_template_id": 12, "default_email_layout_xmlid": "mail.layout", "default_res_ids": [5]}
        every.answers("sale.order.action_quotation_send", {"type": "ir.actions.act_window", "context": form})
        sent = await call(o.OdooSendQuotation, order_id=5)
        assert sent["sent_to"] == "a@example.com"
        assert every.call("sale.order.action_quotation_send").context["discard_logo_check"] is True
        if every.major == 16:
            asked = every.call("sale.order.message_post_with_template")
            assert (asked.ids, asked.args) == ([5], {"template_id": 12, "email_layout_xmlid": "mail.layout"})
            assert asked.context["mark_so_as_sent"] is True
        else:
            assert every.created("mail.compose.message") == {}
            assert every.call("mail.compose.message.create").context["default_template_id"] == 12
            assert every.call("mail.compose.message.action_send_mail").ids == [501]

    async def test_send_to_nobody(self, server: Server) -> None:
        """Odoo would mark it as sent."""
        server.records("sale.order", order())
        server.records("res.partner", {"id": 3})
        with refuses("Acme has no email"):
            await call(o.OdooSendQuotation, order_id=5)
        server.records("sale.order", order(state="cancel"))
        with refuses("S5 is cancelled"):
            await call(o.OdooSendQuotation, order_id=5)
        assert not any("send" in name or "create" in name for name in server.names)

    @pytest.mark.parametrize(
        "opened",
        [True, {}, {"context": {}}, {"context": {"report_action": {"context": {"default_template_id": 12}}}}],
        ids=["nothing", "no context", "no template", "another form"],
    )
    async def test_never_sends_an_empty_email(self, every: Server, opened: Any) -> None:
        """Without a template Odoo sends the email all the same, with nothing in it."""
        every.records("sale.order", order())
        every.records("res.partner", {"id": 3, "email": "a@example.com"})
        every.answers("sale.order.action_quotation_send", opened)
        with refuses("Odoo has no email template for S5, so nothing was sent", OdooError):
            await call(o.OdooSendQuotation, order_id=5)
        assert every.names[-1] == "sale.order.action_quotation_send"


# ---------------------------------------------------------------------------
# Invoices
# ---------------------------------------------------------------------------


def invoice(**changes: Any) -> dict[str, Any]:
    return {
        "id": 9,
        "name": "INV/9",
        "move_type": "out_invoice",
        "state": "posted",
        "payment_state": "not_paid",
        "partner_id": [3, "Acme"],
        "journal_id": [4, "Sales"],
        "company_id": [2, "Other"],
        "amount_total": 121.0,
        "amount_residual": 121.0,
        **changes,
    }


ALL_KINDS = ["out_invoice", "out_refund", "in_invoice", "in_refund"]
OF_INVOICE = {"active_model": "account.move", "active_ids": [9], "active_id": 9}


class TestInvoices:
    async def test_list(self, server: Server) -> None:
        await call(o.OdooListInvoices, kind="vendor_bill", status="cancelled", date_from="2026-01-01")
        assert server.domain("account.move") == [
            ["move_type", "in", ["in_invoice"]],
            ["state", "=", "cancel"],
            ["invoice_date", ">=", "2026-01-01"],
        ]
        await call(o.OdooListInvoices, unpaid=True)
        owed = [["state", "=", "posted"], ["payment_state", "in", ["not_paid", "partial"]]]
        assert server.domain("account.move") == [["move_type", "in", ALL_KINDS], *owed]

    async def test_overdue_by_the_day_of_the_user(self, server: Server, monkeypatch: pytest.MonkeyPatch) -> None:
        class Clock(datetime):
            @classmethod
            def now(cls, tz: Any = None) -> datetime:
                return datetime(2026, 1, 1, 12, tzinfo=UTC).astimezone(tz)

        monkeypatch.setattr(o, "datetime", Clock)
        monkeypatch.setattr(o._Odoo, "zone", timezone(timedelta(hours=14)))
        await call(o.OdooListInvoices, overdue=True)
        assert server.domain("account.move")[-1] == ["invoice_date_due", "<", "2026-01-02"]

    async def test_get(self, every: Server) -> None:
        every.records("account.move", invoice())
        every.records("account.move.line", {"id": 1, "name": "Chair"})
        found = await call(o.OdooGetInvoice, invoice_id=9)
        assert found["lines"][0]["name"] == "Chair"
        [move, either, no_kind, kinds] = every.domain("account.move.line")
        assert (move, either, no_kind) == (["move_id", "=", 9], "|", ["display_type", "=", False])
        assert "product" in kinds[2]
        assert "tax" not in kinds[2]

    async def test_an_entry_is_not_an_invoice(self, server: Server) -> None:
        server.records("account.move", invoice(move_type="entry"))
        for cls in (o.OdooGetInvoice, o.OdooPostInvoice, o.OdooSendInvoice, o.OdooRegisterPayment):
            with refuses("is not an invoice: it is 'entry'"):
                await call(cls, invoice_id=9)

    async def test_create(self, every: Server) -> None:
        every.records("account.move", invoice(id=501, state="draft"))
        every.answers("res.currency.search_read", [{"id": 2, "name": "USD"}])
        await call(
            o.OdooCreateInvoice,
            kind="vendor_bill",
            partner_id=3,
            due_date="2026-02-01",
            currency="usd",
            lines=[{"product_id": 8, "quantity": 2}, {"description": "Work", "price_unit": 50, "tax_ids": [6]}],
        )
        assert every.created("account.move") == {
            "move_type": "in_invoice",
            "partner_id": 3,
            "invoice_date_due": "2026-02-01",
            "invoice_payment_term_id": False,
            "currency_id": 2,
            "invoice_line_ids": [
                [0, 0, {"product_id": 8, "quantity": 2}],
                [0, 0, {"name": "Work", "quantity": 1, "price_unit": 50, "tax_ids": [[6, 0, [6]]]}],
            ],
        }

    async def test_refused_create(self, server: Server) -> None:
        lines = [{"product_id": 8}]
        with refuses("Give due_date or payment_term_id, not both"):
            await call(
                o.OdooCreateInvoice,
                kind="vendor_bill",
                partner_id=3,
                lines=lines,
                due_date="2026-02-01",
                payment_term_id=1,
            )
        for line in ({"quantity": 1}, {"description": "x"}, {"price_unit": 1}):
            with refuses("A line without a product needs description and price_unit"):
                await call(o.OdooCreateInvoice, kind="vendor_bill", partner_id=3, lines=[line])
        with refuses("The currency 'XXX' is not active"):
            await call(o.OdooCreateInvoice, kind="vendor_bill", partner_id=3, lines=lines, currency="XXX")
        assert "account.move.create" not in server.names

    async def test_post(self, every: Server) -> None:
        every.records("account.move", invoice(name="/", state="draft"))

        def post(_: Call) -> bool:
            every.records("account.move", invoice())
            return False

        every.answers("account.move.action_post", post)
        assert (await call(o.OdooPostInvoice, invoice_id=9))["name"] == "INV/9"
        asked = every.call("account.move.action_post")
        assert (asked.ids, asked.args, asked.context["allowed_company_ids"]) == ([9], {}, [2, 1])

    async def test_post_that_did_not(self, server: Server) -> None:
        """Odoo can answer with a form instead of validating."""
        server.records("account.move", invoice(state="draft"))
        server.answers("account.move.action_post", {"type": "ir.actions.act_window"})
        with refuses("Odoo did not validate draft invoice 9: its status is 'draft'", OdooError):
            await call(o.OdooPostInvoice, invoice_id=9)
        server.records("account.move", invoice())
        with refuses("Invoice INV/9 is not a draft"):
            await call(o.OdooPostInvoice, invoice_id=9)
        assert server.names.count("account.move.action_post") == 1

    async def test_send(self, every: Server) -> None:
        every.records("account.move", invoice())
        every.records("res.partner", {"id": 3, "email": "a@example.com"})
        old = {"context": {"default_template_id": 12, "default_email_layout_xmlid": "mail.layout"}}
        every.answers("account.move.action_invoice_sent", old)
        every.answers("account.move.action_send_and_print", {"context": {"default_mail_template_id": 12}})
        assert (await call(o.OdooSendInvoice, invoice_id=9))["sent_to"] == "a@example.com"
        if every.major == 16:
            assert every.call("account.move.message_post_with_template").args["template_id"] == 12
        elif every.major == 17:
            # By email only: this version also prints letters, which are paid.
            assert every.created("account.move.send") == {"checkbox_send_mail": True, "checkbox_download": False}
            sent = every.call("account.move.send.action_send_and_print")
            assert sent.context["default_mail_template_id"] == 12
            assert sent.ids == [501]
        else:
            assert every.created("account.move.send.wizard") == {"sending_methods": ["email"]}
            sent = every.call("account.move.send.wizard.action_send_and_print")
            assert sent.ids == [501]
            assert sent.context.items() >= OF_INVOICE.items()

    @pytest.mark.parametrize(
        ("changes", "text"),
        [
            ({"state": "draft", "name": "/"}, "The draft invoice 9 is not validated"),
            ({"move_type": "in_invoice"}, "Only customer invoices and credit notes can be sent"),
        ],
    )
    async def test_refused_send(self, every: Server, changes: dict[str, Any], text: str) -> None:
        every.records("account.move", invoice(**changes))
        with refuses(text):
            await call(o.OdooSendInvoice, invoice_id=9)
        assert every.names == ["account.move.search_read"]

    @pytest.mark.parametrize("major", [16, 17])
    async def test_never_sends_an_empty_email(self, server: Server, major: int) -> None:
        server.major = major
        server.records("account.move", invoice())
        server.records("res.partner", {"id": 3, "email": "a@example.com"})
        with refuses("Odoo has no email template for invoice INV/9, so nothing was sent", OdooError):
            await call(o.OdooSendInvoice, invoice_id=9)

    async def test_payment(self, every: Server) -> None:
        every.records("account.move", invoice())
        every.records("account.payment", {"id": 30, "amount": 50.0, "memo" if every.major >= 18 else "ref": "Transfer"})
        every.answers("account.payment.register.action_create_payments", {"res_model": "account.payment", "res_id": 30})
        paid = await call(
            o.OdooRegisterPayment, invoice_id=9, amount=50, payment_date="2026-02-01", journal_id=6, memo="Transfer"
        )
        assert paid["payment"]["memo"] == "Transfer"
        assert paid["invoice"]["name"] == "INV/9"
        assert every.created("account.payment.register") == {
            "amount": 50,
            "payment_date": "2026-02-01",
            "journal_id": 6,
            "communication": "Transfer",
        }
        for method in ("create", "action_create_payments"):
            context = every.call(f"account.payment.register.{method}").context
            assert context.items() >= {**OF_INVOICE, "allowed_company_ids": [2, 1]}.items()

    async def test_payment_in_full(self, server: Server) -> None:
        """Since 18 Odoo proposes the next instalment."""
        server.records("account.move", invoice(payment_state="partial", amount_residual=21.0))
        server.answers("account.payment.register.action_create_payments", True)
        assert (await call(o.OdooRegisterPayment, invoice_id=9))["payment"] is None
        assert server.created("account.payment.register") == {"amount": 21.0}

    @pytest.mark.parametrize(
        ("changes", "text"),
        [
            ({"state": "draft"}, "is not validated"),
            ({"payment_state": "paid", "amount_residual": 0.0}, "has nothing left to pay: it is 'paid'"),
            ({"payment_state": "in_payment"}, "has nothing left to pay"),
            ({"amount_residual": 49.99}, "only has 49.99 left to pay, less than 50"),
        ],
    )
    async def test_refused_payment(self, server: Server, changes: dict[str, Any], text: str) -> None:
        server.records("account.move", invoice(**changes))
        with refuses(text):
            await call(o.OdooRegisterPayment, invoice_id=9, amount=50)
        assert server.names == ["account.move.search_read"]

    async def test_credit_note(self, every: Server) -> None:
        every.records("account.move", invoice())
        every.answers("account.move.reversal.reverse_moves", {"res_id": 10})
        await call(o.OdooCreateCreditNote, invoice_id=9, reason="Returned", credit_note_date="2026-02-01")
        values = {"reason": "Returned", "journal_id": 4, "date": "2026-02-01"}
        assert every.created("account.move.reversal") == values
        assert every.call("account.move.reversal.reverse_moves").context.items() >= OF_INVOICE.items()
        assert every.domain("account.move") == [["id", "=", 10]]

    async def test_refused_credit_note(self, server: Server) -> None:
        for changes in ({"state": "draft"}, {"move_type": "out_refund"}):
            server.records("account.move", invoice(**changes))
            with refuses("is not a validated invoice or bill"):
                await call(o.OdooCreateCreditNote, invoice_id=9, reason="x")
        assert set(server.names) == {"account.move.search_read"}


# ---------------------------------------------------------------------------
# Products, stock and purchases
# ---------------------------------------------------------------------------


class TestProducts:
    async def test_list(self, every: Server) -> None:
        await call(o.OdooListProducts, reference="A1", category_id=4, can_be="sold", low_stock=0)
        stocked = ["is_storable", "=", True] if every.major >= 18 else ["detailed_type", "=", "product"]
        assert every.domain("product.product") == [
            "|",
            ["default_code", "=", "A1"],
            ["barcode", "=", "A1"],
            ["categ_id", "child_of", 4],
            ["sale_ok", "=", True],
            ["qty_available", "<=", 0],
            stocked,
        ]

    async def test_without_stock(self, server: Server) -> None:
        fields = fields_of("product.product", 20)
        del fields["qty_available"]
        server.answers("product.product.fields_get", fields)
        with refuses("the Inventory app is not installed"):
            await call(o.OdooListProducts, low_stock=5)

    @pytest.mark.parametrize("kind", ["stocked", "consumable", "service"])
    async def test_create(self, every: Server, kind: str) -> None:
        every.records("product.product", {"id": 501, "name": "Chair"})
        made = await call(o.OdooCreateProduct, name="Chair", kind=kind, price=0, reference="A1", tax_ids=[2])
        assert made["name"] == "Chair"
        if every.major >= 18:
            expected = {"type": "service" if kind == "service" else "consu"}
            expected |= {"is_storable": True} if kind == "stocked" else {}
        else:
            expected = {"detailed_type": {"stocked": "product", "consumable": "consu", "service": "service"}[kind]}
        assert every.created("product.product") == {
            "name": "Chair",
            **expected,
            "lst_price": 0,
            "default_code": "A1",
            "sale_ok": True,
            "purchase_ok": True,
            "taxes_id": [[6, 0, [2]]],
        }

    async def test_update(self, server: Server) -> None:
        server.answers("res.lang.search_read", [{"id": 2, "code": "fr_FR"}])
        server.records("product.product", {"id": 8, "name": "Chaise"})
        await call(o.OdooUpdateProduct, product_id=8, name="Chaise", can_be_sold=False, language="fr_FR")
        assert server.written("product.product") == {"name": "Chaise", "sale_ok": False}
        assert server.call("product.product.write").context["lang"] == "fr_FR"

    async def test_created_and_not_read(self, server: Server) -> None:
        """A product limited to another company disappears for the user who made it."""
        made = await call(o.OdooCreateProduct, name="Chair", kind="service", company_id=2)
        assert server.created("product.product")["company_id"] == 2
        assert made["id"] == 501
        assert made["note"].startswith("The change was made, but the product could not be read afterwards")

    async def test_list_stock(self, server: Server) -> None:
        await call(o.OdooListStock, product_id=8, location_id=6)
        assert server.domain("stock.quant") == [
            ["location_id.usage", "=", "internal"],
            ["product_id", "=", 8],
            ["location_id", "child_of", 6],
        ]


class TestSetStock:
    @pytest.fixture(autouse=True)
    def warehouse(self, server: Server) -> None:
        server.records(
            "stock.location", {"id": 6, "complete_name": "WH/Stock", "usage": "internal", "company_id": [2, "x"]}
        )
        server.records("product.product", {"id": 8, "display_name": "Chair", "tracking": "none"})
        server.records("stock.quant", {"id": 40, "quantity": 25.0})

    @pytest.mark.parametrize("major", VERSIONS)
    async def test_set(self, server: Server, major: int) -> None:
        server.major = major
        # Since 20 a product with no lots has nothing in tracking.
        server.records("product.product", {"id": 8, "tracking": "none" if major < 20 else False})
        done = await call(o.OdooSetStock, product_id=8, location_id=6, quantity=25)
        assert (done["applied"], done["stock"][0]["quantity"]) == (25, 25.0)
        assert server.created("stock.quant") == {"product_id": 8, "location_id": 6, "inventory_quantity": 25}
        applied = server.call("stock.quant.action_apply_inventory")
        assert applied.ids == [501]
        for context in (applied.context, server.call("stock.quant.create").context):
            assert context.items() >= {"inventory_mode": True, "allowed_company_ids": [2, 1]}.items()

    async def test_lots(self, server: Server) -> None:
        server.records("product.product", {"id": 8, "display_name": "Chair", "tracking": "lot"})
        with refuses("Chair is tracked by lot or serial number: give lot_id"):
            await call(o.OdooSetStock, product_id=8, location_id=6, quantity=25)
        await call(o.OdooSetStock, product_id=8, location_id=6, quantity=25, lot_id=3)
        assert server.created("stock.quant")["lot_id"] == 3
        assert server.domain("stock.quant")[-1] == ["lot_id", "=", 3]

    async def test_not_a_warehouse(self, server: Server) -> None:
        server.records("stock.location", {"id": 6, "complete_name": "Customers", "usage": "customer"})
        with refuses("Customers is not a location with stock of the company"):
            await call(o.OdooSetStock, product_id=8, location_id=6, quantity=25)

    @pytest.mark.parametrize(
        "apart",
        [{"package_id": [1, "PACK1"]}, {"owner_id": [3, "Acme"]}, {"lot_id": [2, "L2"]}],
        ids=lambda it: [*it][0],
    )
    async def test_stock_the_count_would_leave_out(self, server: Server, apart: dict[str, Any]) -> None:
        """Odoo counts apart what is in a package or belongs to someone else: 25 would be 35 in the location."""
        loose = {"id": 40, "quantity": 4.0}
        server.records("stock.quant", loose, {"id": 41, "quantity": 10.0, **apart})
        with refuses("Nothing was changed. 10 of Chair in WH/Stock are in a package, belong to someone else or have a"):
            await call(o.OdooSetStock, product_id=8, location_id=6, quantity=25)
        assert "stock.quant.create" not in server.names
        server.records("stock.quant", loose, {"id": 41, "quantity": 0.0, **apart})  # an empty one is not in the way
        await call(o.OdooSetStock, product_id=8, location_id=6, quantity=25)
        assert "stock.quant.create" in server.names

    async def test_conflict(self, server: Server) -> None:
        server.answers("stock.quant.action_apply_inventory", {"res_model": "stock.inventory.conflict"})
        with refuses("Odoo did not apply the count of Chair", OdooError):
            await call(o.OdooSetStock, product_id=8, location_id=6, quantity=25)

    async def test_applied_and_not_read(self, server: Server) -> None:
        server.answers("stock.quant.search_read", [], Refusal(ACCESS, "No", 403))
        done = await call(o.OdooSetStock, product_id=8, location_id=6, quantity=25)
        assert done["note"].startswith("The count was applied, but not read afterwards")


class TestPurchases:
    async def test_list(self, server: Server) -> None:
        for status, states in {"request": ["draft", "sent"], "to_approve": ["to approve"]}.items():
            await call(o.OdooListPurchaseOrders, status=status, partner_id=3)
            assert server.domain("purchase.order") == [["state", "in", states], ["partner_id", "child_of", 3]]

    async def test_create(self, every: Server) -> None:
        every.records("purchase.order", {"id": 501, "name": "P1", "note" if every.major >= 19 else "notes": "<p>x</p>"})
        lines = [{"product_id": 8, "quantity": 5, "price_unit": 55, "tax_ids": [2]}]
        made = await call(o.OdooCreatePurchaseOrder, partner_id=3, lines=lines, origin="S5", note="x")
        assert made["note"] == "x"
        new = every.major >= 19
        line = {"product_id": 8, "product_qty": 5, "price_unit": 55, "tax_ids" if new else "taxes_id": [[6, 0, [2]]]}
        assert every.created("purchase.order") == {
            "partner_id": 3,
            "origin": "S5",
            "note" if new else "notes": "<p>x</p>",
            "order_line": [[0, 0, line]],
        }

    async def test_no_discount_in_16(self, server: Server) -> None:
        server.major = 16
        with refuses("This Odoo has no 'discount' in purchase.order.line"):
            await call(o.OdooCreatePurchaseOrder, partner_id=3, lines=[{"product_id": 8, "discount": 5}])
        assert not server.work

    async def test_get_and_confirm(self, every: Server) -> None:
        every.records("purchase.order", {"id": 5, "name": "P5", "state": "draft", "company_id": [1, "Mine"]})
        await call(o.OdooConfirmPurchaseOrder, order_id=5)
        assert every.call("purchase.order.button_confirm").ids == [5]
        every.records("purchase.order", {"id": 5, "name": "P5", "state": "purchase"})
        every.records("purchase.order.line", {"id": 1, "product_qty": 5.0})
        assert (await call(o.OdooGetPurchaseOrder, order_id=5))["lines"][0]["product_qty"] == 5.0
        with refuses("P5 is not a request any more: its status is 'purchase'"):
            await call(o.OdooConfirmPurchaseOrder, order_id=5)
        assert every.names.count("purchase.order.button_confirm") == 1


# ---------------------------------------------------------------------------
# Projects and messages
# ---------------------------------------------------------------------------


class TestProjects:
    async def test_list_projects(self, server: Server) -> None:
        await call(o.OdooListProjects, search="web", user_id=7)
        assert server.domain("project.project") == [
            "|",
            ["name", "ilike", "web"],
            ["partner_id", "ilike", "web"],
            ["user_id", "=", 7],
        ]

    async def test_list_tasks(self, every: Server) -> None:
        old = every.major == 16
        await call(o.OdooListTasks, user_id=7, due_to="2026-02-01")
        still_open = (
            ["|", ["stage_id", "=", False], ["stage_id.fold", "=", False]]
            if old
            else [["state", "not in", ["1_done", "1_canceled"]]]
        )
        due = "2026-02-01" if old else "2026-02-01 23:59:59"
        assert every.domain("project.task") == [
            *still_open,
            ["user_ids", "in", [7]],
            ["date_deadline", "<=", due],
        ]
        await call(o.OdooListTasks, status="closed")
        done = ["stage_id.fold", "=", True] if old else ["state", "in", ["1_done", "1_canceled"]]
        assert every.domain("project.task") == [done]

    async def test_one_task(self, server: Server) -> None:
        server.records("project.task", {"id": 5, "description": "<p>x</p>"})
        assert (await call(o.OdooListTasks, task_id=5))["items"][0]["description"] == "x"
        asked = server.call("project.task.search_read")
        assert asked.args["domain"] == [["id", "=", 5]]
        assert asked.context["active_test"] is False

    async def test_create(self, every: Server) -> None:
        every.records("project.project", {"id": 2, "name": "Web", "company_id": [2, "Other"]})
        every.records("project.task", {"id": 501, "name": "Home"})
        await call(o.OdooCreateTask, project_id=2, name="Home", deadline="2026-02-01", parent_task_id=4, important=True)
        assert every.created("project.task") == {
            "project_id": 2,
            "name": "Home",
            # Otherwise Odoo assigns it to the user of the key.
            "user_ids": [[6, 0, []]],
            "date_deadline": "2026-02-01" if every.major == 16 else "2026-02-01 23:59:59",
            "parent_id": 4,
            "priority": "1",
        }
        assert every.call("project.task.create").context["allowed_company_ids"] == [2, 1]

    async def test_update(self, server: Server) -> None:
        server.records("project.task", {"id": 5})
        await call(o.OdooUpdateTask, task_id=5, status="done", user_ids=[7], important=False)
        assert server.written("project.task") == {"state": "1_done", "user_ids": [[6, 0, [7]]], "priority": "0"}
        server.major = 16
        o._SESSIONS.clear()
        with refuses("The tasks of this Odoo have no status, only a stage: give stage_id"):
            await call(o.OdooUpdateTask, task_id=5, status="done")


class TestMessages:
    async def test_list(self, every: Server) -> None:
        every.records("sale.order", order(display_name="S5"))
        every.records("mail.message", {"id": 1, "body": "<p>Hello &lt;you&gt;</p>"})
        page = await call(o.OdooListMessages, model="sale.order", record_id=5)
        assert page["items"][0]["body"] == "Hello <you>"
        of_record = [["model", "=", "sale.order"], ["res_id", "=", 5]]
        assert every.domain("mail.message") == [*of_record, ["message_type", "!=", "notification"]]
        await call(o.OdooListMessages, model="sale.order", record_id=5, include_changes=True)
        assert every.domain("mail.message") == of_record

    async def test_without_history(self, server: Server) -> None:
        await closed(
            server, "The records of crm.stage have no history", o.OdooAddNote, model="crm.stage", record_id=1, text="x"
        )

    async def test_without_activities(self, server: Server) -> None:
        fields = fields_of("sale.order", 20)
        del fields["activity_ids"]
        server.answers("sale.order.fields_get", fields)
        server.records("sale.order", order())
        with refuses("The records of sale.order have no activities"):
            await call(o.OdooScheduleActivity, model="sale.order", record_id=5, summary="Call", due_date="2026-02-01")

    async def test_note(self, every: Server) -> None:
        every.records("sale.order", order(display_name="S5"))
        every.answers("sale.order.message_post", [77] if every.major >= 19 else 77)
        done = await call(o.OdooAddNote, model="sale.order", record_id=5, text="<script>x</script>\ny")
        assert done == {"message_id": 77, "record": {"id": 5, "name": "S5"}}
        asked = every.call("sale.order.message_post")
        assert asked.ids == [5]
        assert asked.args == {
            "body": "<p>&lt;script&gt;x&lt;/script&gt;<br>y</p>",
            "message_type": "comment",
            "subtype_xmlid": "mail.mt_note",
            **({"body_is_html": True} if every.major >= 17 else {}),
        }

    async def test_message(self, server: Server) -> None:
        server.records("sale.order", order(display_name="S5"))
        server.records("res.partner", {"id": 3, "display_name": "Acme"})
        server.records("mail.message", {"id": 77, "notified_partner_ids": [3]})
        server.answers("sale.order.message_post", 77)
        sending = {"model": "sale.order", "record_id": 5, "text": "Hello", "partner_ids": [3]}
        sent = await call(o.OdooSendMessage, **sending, subject="Your order")
        assert sent["notified"] == [{"id": 3, "name": "Acme"}]
        asked = server.call("sale.order.message_post").args
        assert (asked["subtype_xmlid"], asked["partner_ids"]) == ("mail.mt_comment", [3])
        assert asked["subject"] == "Your order"
        server.answers("mail.message.search_read", Refusal(ACCESS, "No", 403))
        assert (await call(o.OdooSendMessage, **sending))["notified"] is None

    async def test_message_to_nobody_known(self, server: Server) -> None:
        server.records("sale.order", order(display_name="S5"))
        with refuses("res.partner has no record 3", OdooError):
            await call(o.OdooSendMessage, model="sale.order", record_id=5, text="Hello", partner_ids=[3])
        assert "sale.order.message_post" not in server.names

    @pytest.mark.parametrize("answer", [88, [88], "mail.activity(88,)"])
    async def test_activity(self, every: Server, answer: Any) -> None:
        every.records("sale.order", order(display_name="S5"))
        every.records("mail.activity", {"id": 88, "summary": "Call"})
        every.answers("sale.order.activity_schedule", answer)
        scheduling = {"model": "sale.order", "record_id": 5, "summary": "Call", "due_date": "2026-02-01"}
        assert (await call(o.OdooScheduleActivity, **scheduling, kind="call", note="a & b"))["summary"] == "Call"
        assert every.call("sale.order.activity_schedule").args == {
            "act_type_xmlid": "mail.mail_activity_data_call",
            "date_deadline": "2026-02-01",
            "summary": "Call",
            "note": "<p>a &amp; b</p>",
            "user_id": 7,
        }
        assert every.domain("mail.activity") == [["id", "=", 88]]
