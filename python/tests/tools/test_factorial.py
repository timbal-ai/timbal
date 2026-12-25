"""Factorial HR tools against a simulated API.

No network: requests stop at httpx's transport. The answers copy the examples of the official reference
(https://apidoc.factorialhr.com), they were not recorded from a company.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest
import timbal.tools
from timbal.core.tool import Tool
from timbal.errors import CredentialNotAvailable
from timbal.platform.integrations import Integration
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.tools import _oauth_store
from timbal.tools import factorial as fh
from timbal.tools.factorial import FactorialError
from timbal.types.file import File

KEY = "made-up-key-0123456789"
API = "/api/2026-10-01/resources"
TOKEN_URL = "https://id.factorialhr.com/api/oauth/token"

TOOLS = [
    cls
    for name, cls in sorted(vars(fh).items())
    if isinstance(cls, type) and issubclass(cls, Tool) and name.startswith("Factorial")
]
READERS = {
    "FactorialGetAccount",
    "FactorialGetEmployee",
    "FactorialGetExpense",
    "FactorialGetLeaveBalances",
    "FactorialListApplicationPhases",
    "FactorialListApplications",
    "FactorialListCandidates",
    "FactorialListContracts",
    "FactorialListDocumentFolders",
    "FactorialListDocuments",
    "FactorialListEmployees",
    "FactorialListExpectedTime",
    "FactorialListExpenses",
    "FactorialListHolidays",
    "FactorialListJobPostings",
    "FactorialListJobs",
    "FactorialListLeaveTypes",
    "FactorialListLeaves",
    "FactorialListLegalEntities",
    "FactorialListLocations",
    "FactorialListOpenShifts",
    "FactorialListPlannedShifts",
    "FactorialListRejectionReasons",
    "FactorialListShifts",
    "FactorialListTasks",
    "FactorialListTeams",
    "FactorialListWorkedTime",
}

Reply = httpx.Response | Exception


def page(*rows: dict[str, Any], **meta: Any) -> httpx.Response:
    """A page of a list, as the pagination guide shows it."""
    whole = {"has_next_page": False, "has_previous_page": False, "limit": 25, "total": len(rows), **meta}
    return httpx.Response(200, json={"data": list(rows), "meta": whole})


def unpaged(*rows: dict[str, Any]) -> httpx.Response:
    """A list the API does not paginate, whatever `limit` says."""
    return page(*rows, paginateable=False, limit=None)


def one(status: int = 200, **record: Any) -> httpx.Response:
    return httpx.Response(status, json=record)


class Factorial:
    """Answers the requests in order, and keeps them."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Reply] = []
        self.pauses: list[float] = []

    def answers(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    @property
    def calls(self) -> list[str]:
        return [f"{request.method} {request.url.path.removeprefix(API)}" for request in self.requests]

    def query(self, index: int = -1) -> dict[str, Any]:
        """The query of a request. A list for the filters that take several."""
        found = parse_qs(self.requests[index].url.query.decode(), keep_blank_values=True)
        return {name: values if name.endswith("[]") else values[0] for name, values in found.items()}

    def sent(self, index: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[index].content)

    def form(self, index: int = -1) -> dict[str, list[str]]:
        return parse_qs(self.requests[index].content.decode())


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Factorial:
    simulated = Factorial()

    async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
        await request.aread()
        simulated.requests.append(request)
        assert simulated.replies, f"unexpected request: {request.method} {request.url}"
        reply = simulated.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def pause(seconds: float) -> None:
        simulated.pauses.append(seconds)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(fh, "_pause", pause)
    return simulated


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    _oauth_store.clear()
    for name in fh._SETTINGS:
        monkeypatch.delenv(f"FACTORIAL_{name.upper()}", raising=False)
    monkeypatch.setenv("FACTORIAL_API_KEY", KEY)


async def call(tool: Tool, **arguments: Any) -> Any:
    """Validate the arguments as a model's would be, and run the handler."""
    params = tool.params_model.model_validate(arguments)
    return await tool.handler(**{name: getattr(params, name) for name in type(params).model_fields})


def integration(monkeypatch: pytest.MonkeyPatch, *holds: dict[str, str]) -> Integration:
    """An integration that resolves to each of `holds` in turn, and then to the last one."""
    left = list(holds)

    async def resolve(_self: Integration) -> dict[str, str]:
        return left.pop(0) if len(left) > 1 else left[0]

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("factorial", "1")


# ---------------------------------------------------------------------------
# The set of tools
# ---------------------------------------------------------------------------


class TestTools:
    def test_exported(self) -> None:
        assert len(TOOLS) == 46
        for cls in TOOLS:
            assert cls.__name__ in timbal.tools.__all__
            assert getattr(timbal.tools, cls.__name__) is cls

    def test_only_the_readers_are_read_only(self) -> None:
        assert {cls.__name__ for cls in TOOLS if cls().read_only} == READERS

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_connection_is_not_an_argument(self, cls: type[Tool]) -> None:
        arguments = set(cls().params_model.model_fields)
        assert not {*fh._SETTINGS, "integration", "include_sensitive"} & arguments

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_config_masks_the_secrets(self, cls: Callable[..., Tool]) -> None:
        tool = cls(api_key=KEY, token=KEY, refresh_token=KEY, client_secret=KEY)
        assert KEY not in json.dumps(tool.get_config(), default=str)
        assert KEY not in repr(tool)

    def test_every_tool_has_a_request_test(self) -> None:
        tested = {case.values[0].__name__ for case in READS + WRITES}
        others = {
            "FactorialGetLeaveBalances",
            "FactorialGetExpense",
            "FactorialDownloadDocument",
            "FactorialUploadDocument",
        }
        assert tested | others == {cls.__name__ for cls in TOOLS}


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


def renewed(access: str = "new-token", refresh: str = "new-refresh") -> httpx.Response:
    return one(access_token=access, refresh_token=refresh, expires_in=3600, token_type="Bearer")


OAUTH = {"client_id": "app", "client_secret": "app-secret"}


class TestConnection:
    async def test_the_key_goes_in_its_header_only(self, api: Factorial) -> None:
        api.answers(page())
        await call(fh.FactorialListTeams())
        [request] = api.requests
        assert request.headers["x-api-key"] == KEY
        assert "authorization" not in request.headers
        assert str(request.url) == f"https://api.factorialhr.com{API}/teams/teams?limit=25"

    async def test_a_token_goes_as_bearer(self, api: Factorial) -> None:
        api.answers(page())
        await call(fh.FactorialListTeams(token="a-token"))
        [request] = api.requests
        assert request.headers["authorization"] == "Bearer a-token"
        assert "x-api-key" not in request.headers

    async def test_demo(self, api: Factorial, monkeypatch: pytest.MonkeyPatch) -> None:
        api.answers(page(), page())
        await call(fh.FactorialListTeams(environment="demo"))
        monkeypatch.setenv("FACTORIAL_ENVIRONMENT", "demo")
        await call(fh.FactorialListTeams())
        assert [request.url.host for request in api.requests] == ["api.eu2.demo.factorial.dev"] * 2

    async def test_an_unknown_environment(self, api: Factorial, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FACTORIAL_ENVIRONMENT", "https://elsewhere.example.com")
        with pytest.raises(ValueError, match="'production' or 'demo'"):
            await call(fh.FactorialListTeams())
        assert not api.requests

    async def test_fields_win_over_the_integration_and_the_environment(
        self, api: Factorial, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api.answers(page(), page())
        monkeypatch.setenv("FACTORIAL_TOKEN", "env-token")
        await call(fh.FactorialListTeams(api_key="mine"))
        await call(fh.FactorialListTeams(integration=integration(monkeypatch, {"token": "theirs"}), api_key="mine"))
        for request in api.requests:
            assert request.headers["x-api-key"] == "mine"
            assert "authorization" not in request.headers

    @pytest.mark.parametrize(
        ("holds", "header", "value"),
        [
            ({"api_key": "theirs"}, "x-api-key", "theirs"),
            ({"token": "theirs"}, "authorization", "Bearer theirs"),
            ({"access_token": "theirs"}, "authorization", "Bearer theirs"),
            ({"token": "theirs", "api_key": "wider"}, "authorization", "Bearer theirs"),
        ],
    )
    async def test_integration(
        self, api: Factorial, monkeypatch: pytest.MonkeyPatch, holds: dict[str, str], header: str, value: str
    ) -> None:
        api.answers(page())
        await call(fh.FactorialListTeams(integration=integration(monkeypatch, holds)))
        assert api.requests[0].headers[header] == value
        assert KEY not in str(api.requests[0].headers.raw)

    async def test_the_environment_does_not_complete_an_integration(
        self, api: Factorial, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for holds in ({}, {"environment": "production"}, {"refresh_token": "theirs"}):
            with pytest.raises(ValueError, match="credentials not found") as caught:
                await call(fh.FactorialListTeams(integration=integration(monkeypatch, holds)))
            assert not isinstance(caught.value, CredentialNotAvailable)
        assert not api.requests

    async def test_only_an_absent_connection_can_be_replaced_by_the_platform(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("FACTORIAL_API_KEY")
        with pytest.raises(CredentialNotAvailable):
            await call(fh.FactorialListTeams())
        with pytest.raises(ValueError, match="FACTORIAL_API_KEY") as caught:
            await call(fh.FactorialListTeams(environment="demo"))
        assert not isinstance(caught.value, CredentialNotAvailable)

    @pytest.mark.parametrize(
        ("field", "env", "replaced"),
        [(None, None, True), ("demo", None, False), (None, "demo", False), (None, "production", False)],
    )
    async def test_the_platform_does_not_step_in_for_a_named_environment(
        self, monkeypatch: pytest.MonkeyPatch, field: Any, env: str | None, replaced: bool
    ) -> None:
        """Its connection could belong to the other environment: a demo run would reach real employees."""
        asked: list[str] = []

        async def platform(name: str, _params: dict[str, Any]) -> dict[str, Any]:
            asked.append(name)
            return {"items": []}

        monkeypatch.setattr("timbal.core.tool.execute_tool_proxy", platform)
        monkeypatch.delenv("FACTORIAL_API_KEY")
        if env:
            monkeypatch.setenv("FACTORIAL_ENVIRONMENT", env)
        output = await fh.FactorialListTeams(environment=field, tracing_provider=None)().collect()
        assert asked == (["factorial_list_teams"] if replaced else [])
        assert output.status.code == ("success" if replaced else "error")


class TestOAuth:
    async def test_refresh_token(self, api: Factorial) -> None:
        api.answers(renewed(), page(), page())
        tool = fh.FactorialListTeams(refresh_token="a-refresh", **OAUTH)
        await call(tool)
        await call(tool)
        assert str(api.requests[0].url) == TOKEN_URL
        assert api.form(0) == {
            "grant_type": ["refresh_token"],
            "refresh_token": ["a-refresh"],
            "client_id": ["app"],
            "client_secret": ["app-secret"],
        }
        assert "x-api-key" not in api.requests[0].headers
        assert [request.headers["authorization"] for request in api.requests[1:]] == ["Bearer new-token"] * 2

    async def test_demo_has_its_own_token_server(self, api: Factorial) -> None:
        api.answers(renewed(), page())
        await call(fh.FactorialListTeams(refresh_token="a-refresh", environment="demo", **OAUTH))
        assert str(api.requests[0].url) == "https://id.eu2.demo.factorial.dev/api/oauth/token"

    async def test_public_application(self, api: Factorial) -> None:
        api.answers(renewed(), page())
        await call(fh.FactorialListTeams(refresh_token="a-refresh", client_id="app"))
        assert "client_secret" not in api.form(0)

    async def test_the_new_refresh_token_is_kept(self, api: Factorial, tmp_path: Any) -> None:
        path = tmp_path / "factorial.json"
        api.answers(renewed(), page(), renewed("third-token", "third-refresh"), page())
        await call(fh.FactorialListTeams(refresh_token="a-refresh", token_file=str(path), **OAUTH))
        assert json.loads(path.read_text(encoding="utf-8"))["refresh_token"] == "new-refresh"
        _oauth_store.clear()  # a restart, with the access token already expired
        state = json.loads(path.read_text(encoding="utf-8")) | {"expires_at": 1}
        path.write_text(json.dumps(state), encoding="utf-8")
        await call(fh.FactorialListTeams(token_file=str(path), **OAUTH))
        assert api.form(2)["refresh_token"] == ["new-refresh"]

    async def test_an_expired_token_is_renewed_and_the_request_repeated_once(self, api: Factorial) -> None:
        expired = one(401, errors=None)
        tool = fh.FactorialApproveLeave(token="old", refresh_token="a-refresh", **OAUTH)
        api.answers(expired, renewed(), one(id="7", approved=True))
        assert (await call(tool, leave_id="7"))["status"] == "approved"
        assert api.requests[2].headers["authorization"] == "Bearer new-token"
        assert api.sent(2) == {"id": "7"}
        _oauth_store.clear()
        api.answers(expired, renewed(), expired)
        with pytest.raises(FactorialError, match="refused the OAuth token"):
            await call(tool, leave_id="7")

    async def test_an_integration_is_asked_again_for_its_token(
        self, api: Factorial, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api.answers(one(401, errors=None), page())
        await call(fh.FactorialListTeams(integration=integration(monkeypatch, {"token": "old"}, {"token": "new"})))
        assert api.requests[1].headers["authorization"] == "Bearer new"

    async def test_a_refused_token_never_becomes_a_key(self, api: Factorial, monkeypatch: pytest.MonkeyPatch) -> None:
        api.answers(one(401, errors=None))
        connection = integration(monkeypatch, {"token": "old", "api_key": "wider"})
        with pytest.raises(FactorialError, match="renew it, or sign in again"):
            await call(fh.FactorialListTeams(integration=connection))
        assert len(api.requests) == 1

    async def test_a_spent_refresh_token(self, api: Factorial) -> None:
        api.answers(one(400, error="invalid_grant", error_description="revoked"))
        with pytest.raises(FactorialError, match="spent or revoked: sign in again"):
            await call(fh.FactorialListTeams(refresh_token="a-refresh", **OAUTH))

    async def test_a_refresh_token_needs_the_application(self, api: Factorial) -> None:
        with pytest.raises(ValueError, match="client_id"):
            await call(fh.FactorialListTeams(refresh_token="a-refresh"))
        assert not api.requests


# ---------------------------------------------------------------------------
# What each tool asks for
# ---------------------------------------------------------------------------


def reads(cls: type[Tool], path: str, query: dict[str, Any], **arguments: Any) -> Any:
    return pytest.param(cls, arguments, path, {"limit": "25", **query}, id=f"{cls.__name__}-{len(arguments)}")


PEOPLE = {"only_managers": "false", "only_active": "true"}
SHIFTS = {"half_day": "false", "sort_created_at_asc": "true"}
LEAVES = {"include_deleted_leaves": "false", "include_leave_type": "true", "include_duration": "true"}
WORKED = {"include_time_range_category": "false", "include_non_attendable_employees": "false"}
EXPENSES = {"include_grouped": "true", "include_attachments": "false", "include_manual_drafts": "false"}
DOCUMENTS = {"by_trash_bin": "false", "by_pending_assignment": "false"}
MAY = {"start_on": "2026-05-01", "end_on": "2026-05-31"}

READS = [
    pytest.param(fh.FactorialGetAccount, {}, "/api_public/credentials", {}, id="FactorialGetAccount"),
    pytest.param(fh.FactorialGetEmployee, {"employee_id": 2}, "/employees/employees/2", {}, id="FactorialGetEmployee"),
    reads(fh.FactorialListEmployees, "/employees/employees", PEOPLE),
    reads(
        fh.FactorialListEmployees,
        "/employees/employees",
        {
            "full_text_name": "Ana Lopez",
            "emails[]": ["ana@example.com"],
            "ids[]": ["2", "3"],
            "team_ids[]": ["4"],
            "location_ids[]": ["5"],
            "legal_entity_ids[]": ["6"],
            "company_identifier": "A-1",
            "only_managers": "true",
            "only_active": "false",
            "updated_at_gteq": "2026-01-31",
            "limit": "10",
            "after_id": "MTY=",
        },
        name="Ana Lopez",
        emails=["ana@example.com"],
        employee_ids=[2, "3"],
        team_ids=["4"],
        location_ids=["5"],
        legal_entity_ids=["6"],
        company_identifier="A-1",
        only_managers=True,
        include_terminated=True,
        updated_since="2026-01-31",
        limit=10,
        cursor="MTY=",
    ),
    reads(fh.FactorialListContracts, "/contracts/reference_contracts", {"employee_ids[]": ["2"]}, employee_ids=["2"]),
    reads(
        fh.FactorialListContracts,
        "/contracts/contract_versions",
        {"date": "2026-01-31"},
        history=True,
        effective_until="2026-01-31",
    ),
    reads(fh.FactorialListTeams, "/teams/teams", {"ids[]": ["1"]}, team_ids=["1"]),
    reads(
        fh.FactorialListLocations,
        "/locations/locations",
        {"ids[]": ["1"], "employee_ids[]": ["2"]},
        location_ids=["1"],
        employee_ids=["2"],
    ),
    reads(fh.FactorialListLegalEntities, "/companies/legal_entities", {}),
    reads(fh.FactorialListJobs, "/job_catalog/tree_nodes", {"node_type": "jobcatalog_treerole"}),
    reads(
        fh.FactorialListJobs,
        "/job_catalog/tree_nodes",
        {
            "node_type": "jobcatalog_treelevel",
            "ancestor_uuids[]": ["jobcatalog_treerole-1"],
            "uuids[]": ["jobcatalog_treelevel-14"],
        },
        kind="level",
        under=["jobcatalog_treerole-1"],
        uuids=["jobcatalog_treelevel-14"],
    ),
    reads(fh.FactorialListLeaveTypes, "/timeoff/leave_types", {"active": "true"}),
    reads(
        fh.FactorialListLeaveTypes,
        "/timeoff/leave_types",
        {"employee_id": "2", "reference_date": "2026-05-01"},
        employee_id="2",
        on="2026-05-01",
        include_inactive=True,
    ),
    reads(
        fh.FactorialListLeaves,
        "/timeoff/leaves",
        {
            **LEAVES,
            "from": "2026-05-01",
            "to": "2026-05-31",
            "employee_ids[]": ["2"],
            "leave_type_id[]": ["36"],
            "ids[]": ["9"],
        },
        **MAY,
        employee_ids=["2"],
        leave_type_ids=["36"],
        leave_ids=["9"],
    ),
    reads(
        fh.FactorialListHolidays,
        "/holidays/company_holidays",
        {"start_at": "2026-05-01", "end_at": "2026-05-31", "employee_ids[]": ["2"], "location_ids[]": ["1"]},
        **MAY,
        employee_ids=["2"],
        location_ids=["1"],
    ),
    reads(
        fh.FactorialListShifts,
        "/attendance/shifts",
        {**SHIFTS, **MAY, "employee_ids[]": ["2"], "workable": "true"},
        **MAY,
        employee_ids=["2"],
        kind="work",
    ),
    reads(fh.FactorialListShifts, "/attendance/shifts", {**SHIFTS, **MAY, "workable": "false"}, **MAY, kind="breaks"),
    reads(fh.FactorialListOpenShifts, "/attendance/open_shifts", {"employee_ids[]": ["2"]}, employee_ids=["2"]),
    reads(
        fh.FactorialListWorkedTime,
        "/attendance/worked_times",
        {**WORKED, **MAY, "employee_ids[]": ["2"]},
        **MAY,
        employee_ids=["2"],
    ),
    reads(
        fh.FactorialListExpectedTime,
        "/attendance/estimated_times",
        {**MAY, "employee_ids[]": ["2"]},
        **MAY,
        employee_ids=["2"],
    ),
    reads(
        fh.FactorialListPlannedShifts,
        "/shift_management/shifts",
        {
            "start_at": "2026-05-01",
            "end_at": "2026-05-31",
            "only_published": "true",
            "employee_ids[]": ["2"],
            "location_ids[]": ["1"],
        },
        **MAY,
        employee_ids=["2"],
        location_ids=["1"],
    ),
    reads(
        fh.FactorialListPlannedShifts,
        "/shift_management/shifts",
        {"start_at": "2026-05-01", "end_at": "2026-05-31", "only_published": "false"},
        **MAY,
        include_drafts=True,
    ),
    reads(
        fh.FactorialListDocuments,
        "/documents/documents",
        {**DOCUMENTS, "employee_ids[]": ["2"], "folder_id": "10", "leave_id": "9", "ids[]": ["1"]},
        employee_ids=["2"],
        folder_id="10",
        leave_id="9",
        document_ids=["1"],
    ),
    reads(fh.FactorialListDocuments, "/documents/documents", {**DOCUMENTS, "by_trash_bin": "true"}, in_trash=True),
    reads(
        fh.FactorialListDocumentFolders, "/documents/folders", {"name": "Payslips", "active": "true"}, name="Payslips"
    ),
    reads(fh.FactorialListExpenses, "/expenses/expensables", EXPENSES),
    reads(
        fh.FactorialListExpenses,
        "/expenses/expensables",
        {
            **EXPENSES,
            "include_manual_drafts": "true",
            "employee_ids[]": ["2"],
            "status[]": ["approved", "draft"],
            "from": "2026-05-01",
            "to": "2026-05-31",
            "search": "dinner",
        },
        **MAY,
        employee_ids=["2"],
        status=["approved", "draft"],
        search="dinner",
    ),
    reads(
        fh.FactorialListTasks,
        "/tasks/tasks",
        {"task_status": "todo", "due_on": "2026-05-31", "ids[]": ["1"]},
        status="todo",
        due_on="2026-05-31",
        task_ids=["1"],
    ),
    reads(
        fh.FactorialListJobPostings,
        "/ats/job_postings",
        {"status": "published", "team_id": "4", "location_id": "1", "ids[]": ["1"]},
        status="published",
        team_id="4",
        location_id="1",
        job_posting_ids=["1"],
    ),
    reads(
        fh.FactorialListCandidates,
        "/ats/candidates",
        {"job_posting_ids[]": ["1"], "emails[]": ["ana@example.com"], "ids[]": ["3"], "talent_pool": "true"},
        job_posting_ids=["1"],
        emails=["ana@example.com"],
        candidate_ids=["3"],
        talent_pool=True,
    ),
    reads(
        fh.FactorialListApplications,
        "/ats/applications",
        {
            "ats_job_posting_id": "1",
            "ats_application_phase_id": "5",
            "ats_candidate_ids[]": ["3"],
            "qualified": "false",
            "search": "ana",
            "ids[]": ["8"],
        },
        job_posting_id="1",
        phase_id="5",
        candidate_ids=["3"],
        qualified=False,
        search="ana",
        application_ids=["8"],
    ),
    reads(
        fh.FactorialListApplicationPhases,
        "/ats/application_phases",
        {"ats_job_posting_ids[]": ["1", "2"]},
        job_posting_ids=["1", "2"],
    ),
    reads(fh.FactorialListRejectionReasons, "/ats/rejection_reasons", {}),
]


def writes(cls: type[Tool], request: str, body: dict[str, Any] | None, **arguments: Any) -> Any:
    return pytest.param(cls, arguments, request, body, id=f"{cls.__name__}-{len(arguments)}")


NINE, FIVE = "2026-06-23T09:00:00+02:00", "2026-06-23T17:00:00+02:00"

WRITES = [
    writes(
        fh.FactorialUpdateEmployee,
        "PUT /employees/employees/2",
        {"id": "2", "phone_number": "600000000", "manager_id": "3"},
        employee_id="2",
        phone_number="600000000",
        manager_id="3",
    ),
    writes(
        fh.FactorialCreateLeave,
        "POST /timeoff/leaves",
        {
            "employee_id": "2",
            "leave_type_id": "36",
            "start_on": "2026-05-04",
            "finish_on": "2026-05-08",
            "description": "Trip",
        },
        employee_id="2",
        leave_type_id="36",
        start_on="2026-05-04",
        finish_on="2026-05-08",
        description="Trip",
    ),
    writes(
        fh.FactorialCreateLeave,
        "POST /timeoff/leaves",
        {
            "employee_id": "2",
            "leave_type_id": "36",
            "start_on": "2026-05-04",
            "finish_on": "2026-05-04",
            "hours_amount_in_cents": 250,
            "start_time": "09:30",
        },
        employee_id="2",
        leave_type_id="36",
        start_on="2026-05-04",
        hours=2.5,
        start_time="09:30",
    ),
    writes(
        fh.FactorialUpdateLeave,
        "PUT /timeoff/leaves/7",
        {"id": "7", "finish_on": "2026-05-08", "half_day": "end_of_day"},
        leave_id="7",
        finish_on="2026-05-08",
        half_day="end_of_day",
    ),
    writes(fh.FactorialDeleteLeave, "DELETE /timeoff/leaves/7", None, leave_id="7"),
    writes(fh.FactorialApproveLeave, "POST /timeoff/leaves/approve", {"id": "7"}, leave_id="7"),
    writes(
        fh.FactorialRejectLeave,
        "POST /timeoff/leaves/reject",
        {"id": "7", "reason": "Too many away"},
        leave_id="7",
        reason="Too many away",
    ),
    writes(
        fh.FactorialClock,
        "POST /attendance/shifts/clock_in",
        {"employee_id": "2", "now": NINE, "location_type": "work_from_home", "workplace_id": "1"},
        employee_id="2",
        action="clock_in",
        at=NINE,
        location_type="work_from_home",
        workplace_id="1",
    ),
    writes(
        fh.FactorialClock,
        "POST /attendance/shifts/break_start",
        {"employee_id": "2", "now": NINE, "time_settings_break_configuration_id": "4", "observations": "Lunch"},
        employee_id="2",
        action="break_start",
        at=NINE,
        break_configuration_id="4",
        observations="Lunch",
    ),
    writes(
        fh.FactorialCreateShift,
        "POST /attendance/shifts",
        {
            "employee_id": "2",
            "date": "2026-06-23",
            "reference_date": "2026-06-23",
            "clock_in": NINE,
            "clock_out": FIVE,
            "workable": True,
            "source": "api",
            "location_type": "office",
        },
        employee_id="2",
        clock_in=NINE,
        clock_out=FIVE,
        location_type="office",
    ),
    writes(
        fh.FactorialUpdateShift,
        "PUT /attendance/shifts/5",
        {"id": "5", "clock_out": FIVE, "observations": "Forgot to clock out"},
        shift_id="5",
        clock_out=FIVE,
        observations="Forgot to clock out",
    ),
    writes(fh.FactorialDeleteShift, "DELETE /attendance/shifts/5", None, shift_id="5"),
    writes(
        fh.FactorialCreateTask,
        "POST /tasks/tasks",
        {"name": "Review", "status": "todo", "content": "Q3", "due_on": "2026-05-31", "author_employee_id": "2"},
        name="Review",
        content="Q3",
        due_on="2026-05-31",
        author_employee_id="2",
    ),
    writes(fh.FactorialUpdateTask, "PUT /tasks/tasks/1", {"id": "1", "status": "done"}, task_id="1", status="done"),
    writes(
        fh.FactorialCreateApplication,
        "POST /ats/applications/apply",
        {
            "ats_job_posting_id": "1",
            "first_name": "Ana",
            "last_name": "Gil",
            "email": "ana@example.com",
            "phone": "600000000",
            "cover_letter": "Hello",
            "source": "linkedin",
            "consent_to_talent_pool": False,
        },
        job_posting_id="1",
        first_name="Ana",
        last_name="Gil",
        email="ana@example.com",
        phone="600000000",
        cover_letter="Hello",
        source="linkedin",
        consent_to_talent_pool=False,
    ),
    writes(
        fh.FactorialMoveApplication,
        "POST /ats/applications/move_to_phase",
        {"id": "8", "ats_application_phase_id": "5"},
        application_id="8",
        phase_id="5",
    ),
    writes(
        fh.FactorialSetApplicationQualified,
        "PUT /ats/applications/8",
        {"id": "8", "qualified": False, "ats_rejection_reason_id": "4", "disqualified_reason": "No visa"},
        application_id="8",
        qualified=False,
        rejection_reason_id="4",
        comment="No visa",
    ),
    writes(
        fh.FactorialSetApplicationQualified,
        "PUT /ats/applications/8",
        {"id": "8", "qualified": True},
        application_id="8",
        qualified=True,
    ),
    # These two answer with a list, or need the company first. Their own tests are below.
    writes(
        fh.FactorialMarkExpensesPaid, "POST /expenses/expensables/bulk_set_to_paid", {"ids": ["1"]}, expense_ids=[1]
    ),
    writes(
        fh.FactorialCreateEmployee,
        "POST /employees/employees/create_with_contract",
        {
            "company_id": "1",
            "first_name": "Ana",
            "last_name": "Gil",
            "email": "ana@example.com",
            "contract_starts_on": "2026-05-04",
            "contract_effective_on": "2026-05-04",
            "has_trial_period": True,
            "trial_period_ends_on": "2026-08-04",
            "job_catalog_tree_node_uuid": "jobcatalog_treelevel-14",
        },
        first_name="Ana",
        last_name="Gil",
        email="ana@example.com",
        starts_on="2026-05-04",
        trial_period_ends_on="2026-08-04",
        job_level_uuid="jobcatalog_treelevel-14",
    ),
]


class TestRequests:
    @pytest.mark.parametrize(("cls", "arguments", "path", "query"), READS)
    async def test_read(
        self, api: Factorial, cls: type[Tool], arguments: dict[str, Any], path: str, query: dict[str, Any]
    ) -> None:
        api.answers(page() if "limit" in query or cls is fh.FactorialGetAccount else one(id="2"))
        await call(cls(), **arguments)
        assert api.calls == [f"GET {path}"]
        assert api.query() == query

    @pytest.mark.parametrize(("cls", "arguments", "request_line", "body"), WRITES)
    async def test_write(
        self, api: Factorial, cls: type[Tool], arguments: dict[str, Any], request_line: str, body: dict[str, Any]
    ) -> None:
        if cls is fh.FactorialCreateEmployee:
            api.answers(page({"company_id": "1"}))
        answer = {"id": "7", "company_id": "1"}
        api.answers(httpx.Response(200, json=[answer] if cls is fh.FactorialMarkExpensesPaid else answer))
        await call(cls(), **arguments)
        assert api.calls[-1] == request_line
        if body is None:
            assert not api.requests[-1].content
        else:
            assert api.sent() == body


# ---------------------------------------------------------------------------
# Lists
# ---------------------------------------------------------------------------


class TestPagination:
    async def test_a_page_with_more(self, api: Factorial) -> None:
        api.answers(page({"id": "17"}, {"id": "27"}, has_next_page=True, end_cursor="Mjc=", total=85, limit=2))
        assert await call(fh.FactorialListTeams(), limit=2) == {
            "items": [{"id": "17"}, {"id": "27"}],
            "count": 2,
            "total": 85,
            "has_more": True,
            "next_cursor": "Mjc=",
        }

    async def test_the_last_page(self, api: Factorial) -> None:
        api.answers(page({"id": "1"}, end_cursor="MQ=="))
        found = await call(fh.FactorialListTeams())
        assert (found["has_more"], found["next_cursor"]) == (False, None)

    async def test_a_list_the_api_does_not_paginate(self, api: Factorial) -> None:
        rows = [{"id": str(number), "employee_id": "2"} for number in range(5)]
        seen, cursor = [], None
        for _ in range(3):
            api.answers(unpaged(*rows))
            found = await call(fh.FactorialListShifts(), **MAY, limit=2, **({"cursor": cursor} if cursor else {}))
            assert "after_id" not in api.query()
            assert found["total"] == 5
            seen += [row["id"] for row in found["items"]]
            cursor = found["next_cursor"]
        assert seen == ["0", "1", "2", "3", "4"]
        assert cursor is None

    @pytest.mark.parametrize("cursor", ["offset:-1", "offset:x", "a b", "a&limit=100", ""])
    async def test_a_made_up_cursor(self, api: Factorial, cursor: str) -> None:
        with pytest.raises(ValueError):
            await call(fh.FactorialListShifts(), **MAY, cursor=cursor)
        assert not api.requests

    async def test_an_answer_that_is_not_a_list(self, api: Factorial) -> None:
        api.answers(one(ok=True))
        with pytest.raises(FactorialError, match="did not answer with a list"):
            await call(fh.FactorialListTeams())


class TestValidation:
    @pytest.mark.parametrize(
        ("cls", "arguments", "message"),
        [
            (fh.FactorialGetEmployee, {"employee_id": "2/../3"}, "pattern"),
            (fh.FactorialGetEmployee, {"employee_id": ""}, "pattern"),
            (fh.FactorialGetEmployee, {"employee_id": True}, "string"),
            (fh.FactorialListTeams, {"team_ids": []}, "at least 1"),
            (fh.FactorialListTeams, {"limit": 101}, "100"),
            (fh.FactorialListLeaves, {"start_on": "04/05/2026"}, "YYYY-MM-DD"),
            (fh.FactorialListLeaves, {"start_on": "2026-05-31", "end_on": "2026-05-01"}, "wrong way round"),
            (fh.FactorialListContracts, {"effective_until": "2026-05-01"}, "history=true"),
            (fh.FactorialListLeaveTypes, {"on": "2026-05-01"}, "employee_id"),
            (fh.FactorialListShifts, {"start_on": "2026-05-01", "end_on": "2026-06-01"}, "at most 31 days. Give emp"),
            (
                fh.FactorialListWorkedTime,
                {"start_on": "2025-01-01", "end_on": "2026-06-01", "employee_ids": ["2"]},
                "at most 366 days",
            ),
            (fh.FactorialListExpenses, {"start_on": "2026-05-01"}, "both start_on and end_on"),
            (fh.FactorialListExpenses, {"status": []}, "at least 1"),
            (fh.FactorialGetLeaveBalances, {"employee_ids": [str(i) for i in range(26)]}, "at most 25"),
            (fh.FactorialUpdateEmployee, {"employee_id": "2"}, "Nothing to change"),
            (fh.FactorialUpdateEmployee, {"employee_id": "2", "manager_id": "2"}, "their own manager"),
            (fh.FactorialUpdateTask, {"task_id": "1"}, "Nothing to change"),
            (fh.FactorialUpdateLeave, {"leave_id": "7"}, "Nothing to change"),
            (fh.FactorialUpdateShift, {"shift_id": "5"}, "Nothing to change"),
            (fh.FactorialUpdateShift, {"shift_id": "5", "clock_in": "2026-06-23T09:00:00"}, "no UTC offset"),
            (fh.FactorialUpdateShift, {"shift_id": "5", "clock_in": "9am"}, "is not a time"),
            (fh.FactorialCreateShift, {"employee_id": "2", "clock_in": FIVE, "clock_out": NINE}, "ends after"),
            (
                fh.FactorialCreateShift,
                {"employee_id": "2", "clock_in": NINE, "clock_out": FIVE, "break_configuration_id": "1"},
                "only for a break",
            ),
            (
                fh.FactorialClock,
                {"employee_id": "2", "action": "clock_out", "at": FIVE, "workplace_id": "1"},
                "only for clock_in",
            ),
            (
                fh.FactorialClock,
                {"employee_id": "2", "action": "clock_in", "at": FIVE, "break_configuration_id": "1"},
                "only for break_start",
            ),
            (
                fh.FactorialSetApplicationQualified,
                {"application_id": "8", "qualified": True, "comment": "x"},
                "only for rejecting",
            ),
        ],
    )
    async def test_refused_before_asking(
        self, api: Factorial, cls: type[Tool], arguments: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            await call(cls(), **arguments)
        assert not api.requests

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"finish_on": "2026-05-01"}, "wrong way round"),
            ({"finish_on": "2026-05-05", "open_ended": True}, "not both"),
            ({"hours": 2, "half_day": "end_of_day"}, "not both"),
            ({"start_time": "09:00"}, "only works with hours"),
            ({"hours": 2, "start_time": "9:00"}, "pattern"),
        ],
    )
    async def test_leaves(self, api: Factorial, arguments: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(
                fh.FactorialCreateLeave(), employee_id="2", leave_type_id="36", start_on="2026-05-04", **arguments
            )
        assert not api.requests


# ---------------------------------------------------------------------------
# People
# ---------------------------------------------------------------------------

EMPLOYEE = {
    "id": "2",
    "access_id": "1",
    "first_name": "Ana",
    "last_name": "Blanco Perez",
    "full_name": "Ana Blanco Perez",
    "email": "ana@example.com",
    "birthday_on": "1990-06-06",
    "identifier": "QKG587532Y",
    "bank_number": "ES6220809324751871912999",
    "social_security_number": "150126298420",
    "disability_percentage_cents": 3300,
    "terminated_on": None,
    "manager_id": "1",
    "active": True,
    "something_new": "x",
}
CONTRACT = {
    "id": "1",
    "employee_id": "2",
    "job_title": "Designer",
    "salary_amount": 3000000,
    "salary_currency": "EUR",
    "salary_frequency": "yearly",
    "working_hours": 40,
    "working_time_percentage_in_cents": 8000,
}


class TestPeople:
    async def test_the_account(self, api: Factorial) -> None:
        api.answers(page({"id": "company-1", "company_id": "1", "legal_name": "Acme Inc.", "email": None, "tin": "H1"}))
        assert await call(fh.FactorialGetAccount()) == {
            "accounts": [{"company_id": "1", "legal_name": "Acme Inc."}],
            "api_version": "2026-10-01",
        }

    async def test_sensitive_data_is_left_out_by_default(self, api: Factorial) -> None:
        api.answers(one(**EMPLOYEE), page(EMPLOYEE), one(**EMPLOYEE))
        profile = await call(fh.FactorialGetEmployee(), employee_id="2")
        listed = await call(fh.FactorialListEmployees(include_sensitive=True))
        updated = await call(fh.FactorialUpdateEmployee(), employee_id="2", first_name="Ana")
        for employee in (profile, *listed["items"], updated):
            assert not {"birthday_on", "identifier", "bank_number", "social_security_number"} & set(employee)
            assert employee["full_name"] == "Ana Blanco Perez"
            assert "terminated_on" not in employee  # it has no value
            assert "something_new" not in employee
        assert updated["changed"] == ["first_name"]

    async def test_sensitive_data_on_request(self, api: Factorial) -> None:
        api.answers(one(**EMPLOYEE))
        tool = fh.FactorialGetEmployee(include_sensitive=True)
        profile = await call(tool, employee_id="2")
        assert profile["bank_number"] == EMPLOYEE["bank_number"]
        assert profile["disability_percentage"] == 33
        assert tool.get_config()["include_sensitive"]["value"] is True

    async def test_salaries(self, api: Factorial) -> None:
        api.answers(page(CONTRACT), page(CONTRACT))
        [plain] = (await call(fh.FactorialListContracts()))["items"]
        [full] = (await call(fh.FactorialListContracts(include_sensitive=True)))["items"]
        assert plain == {
            "id": "1",
            "employee_id": "2",
            "job_title": "Designer",
            "working_hours": 40,
            "working_time_percentage": 80,
        }
        assert full["salary_amount_in_cents"] == 3000000
        assert (full["salary_currency"], full["salary_frequency"]) == ("EUR", "yearly")


# ---------------------------------------------------------------------------
# Time off
# ---------------------------------------------------------------------------

LEAVE = {
    "id": "1",
    "employee_id": "2",
    "start_on": "2028-09-05",
    "finish_on": "2028-09-05",
    "half_day": None,
    "leave_type_name": "Holidays",
    "approved": True,
    "hours_amount_in_cents": 800,
    "duration_attributes": {
        "accrues_list": {"2028": 1.0},
        "used_units": {"days": {"2028": 1.0}, "hours": {"2028": 8.0}},
    },
    "days_taken": 1.0,
}


class TestLeaves:
    @pytest.mark.parametrize(
        ("status", "query"),
        [
            ("approved", {"approved": "true"}),
            ("rejected", {"approved": "false"}),
            ("pending", {"include_pending": "true"}),
            ("approved_or_pending", {"approved": "true", "include_pending": "true"}),
        ],
    )
    async def test_status_filter(self, api: Factorial, status: str, query: dict[str, str]) -> None:
        api.answers(page())
        await call(fh.FactorialListLeaves(), status=status)
        assert api.query() == {"limit": "25", **LEAVES, **query}

    async def test_a_leave(self, api: Factorial) -> None:
        api.answers(page(LEAVE, {"id": "2", "approved": None}, {"id": "3", "approved": False}))
        leaves = (await call(fh.FactorialListLeaves()))["items"]
        assert leaves[0] == {
            "id": "1",
            "employee_id": "2",
            "start_on": "2028-09-05",
            "finish_on": "2028-09-05",
            "leave_type_name": "Holidays",
            "hours": 8,
            "days_taken": 1.0,
            "used_units_by_year": {"days": {"2028": 1.0}, "hours": {"2028": 8.0}},
            "status": "approved",
        }
        assert [leave["status"] for leave in leaves[1:]] == ["pending", "rejected"]

    async def test_a_leave_without_an_end_has_to_be_asked_for(self, api: Factorial) -> None:
        api.answers(one(201, **LEAVE), one(201, **LEAVE))
        arguments = {"employee_id": "2", "leave_type_id": "36", "start_on": "2026-05-04"}
        await call(fh.FactorialCreateLeave(), **arguments)
        assert api.sent()["finish_on"] == "2026-05-04"
        await call(fh.FactorialCreateLeave(), **arguments, open_ended=True)
        assert "finish_on" not in api.sent()

    async def test_still_pending_after_one_approval(self, api: Factorial) -> None:
        api.answers(one(id="7", approved=None))
        assert await call(fh.FactorialApproveLeave(), leave_id="7") == {"id": "7", "status": "pending"}

    async def test_a_record_wrapped_in_data(self, api: Factorial) -> None:
        api.answers(one(data={"id": "7", "approved": True}))
        assert (await call(fh.FactorialApproveLeave(), leave_id="7"))["status"] == "approved"

    async def test_leave_types_give_days(self, api: Factorial) -> None:
        api.answers(page({"id": "1", "name": "Annual Leave", "max_days_in_cents": 5000, "min_days_in_cents": 50}))
        [kind] = (await call(fh.FactorialListLeaveTypes()))["items"]
        assert kind == {"id": "1", "name": "Annual Leave", "max_days": 50, "min_days": 0.5}

    async def test_balances(self, api: Factorial) -> None:
        stat = {"employee_id": "42", "allowance_id": "10", "available_days": "8.0", "cycles": [{"id": "x"}]}
        api.answers(
            page(stat, has_next_page=True, end_cursor="NDI="),
            page({**stat, "employee_id": "43", "available_days": "3.5"}),
            page({"id": "10", "name": "Holiday Allowance", "allowance_type": "days"}),
        )
        found = await call(fh.FactorialGetLeaveBalances(), employee_ids=["42", "43"], on="2026-05-01")
        assert api.calls == ["GET /timeoff/allowance_stats"] * 2 + ["GET /timeoff/allowances"]
        assert api.query(0) == {"employee_ids[]": ["42", "43"], "reference_date": "2026-05-01", "limit": "100"}
        assert api.query(1) == {**api.query(0), "after_id": "NDI="}
        assert api.query(2) == {"ids[]": ["10"], "limit": "100"}
        named = {"allowance_id": "10", "allowance": "Holiday Allowance", "unit": "days"}
        assert found["items"] == [
            {"employee_id": "42", "available_days": "8.0", **named},
            {"employee_id": "43", "available_days": "3.5", **named},
        ]

    async def test_one_employee_out_of_reach_empties_the_balances_of_all(self, api: Factorial) -> None:
        api.answers(page(), page())
        with pytest.raises(FactorialError, match="one at a time"):
            await call(fh.FactorialGetLeaveBalances(), employee_ids=["42", "43"])
        assert await call(fh.FactorialGetLeaveBalances(), employee_ids=["42"]) == {"items": []}


# ---------------------------------------------------------------------------
# Attendance
# ---------------------------------------------------------------------------


class TestAttendance:
    async def test_where_somebody_clocked_is_not_returned(self, api: Factorial) -> None:
        shift = {"id": "1", "clock_in": "08:30", "in_location_latitude": 37.7, "in_location_longitude": -122.4}
        api.answers(unpaged(shift))
        [found] = (await call(fh.FactorialListShifts(), **MAY))["items"]
        assert found == {"id": "1", "clock_in": "08:30"}

    async def test_worked_time_by_type(self, api: Factorial) -> None:
        blocks = [
            {"minutes": 240, "time_type": "regular"},
            {"minutes": 240, "time_type": "regular"},
            {"minutes": 30, "time_type": "overtime"},
        ]
        row = {"id": "1_2024-07-01", "employee_id": "1", "date": "2024-07-01", "minutes": 510}
        api.answers(page({**row, "worked_time_blocks": blocks}, {**row, "worked_time_blocks": None}))
        found = (await call(fh.FactorialListWorkedTime(), **MAY))["items"]
        day = {"employee_id": "1", "date": "2024-07-01", "minutes": 510}
        assert found == [{**day, "minutes_by_type": {"regular": 480, "overtime": 30}}, day]

    async def test_now_is_the_time_at_the_workplace(self, api: Factorial, monkeypatch: pytest.MonkeyPatch) -> None:
        import zoneinfo
        from datetime import timedelta, timezone

        asked: list[str] = []

        def zone(name: str) -> timezone:  # Windows has no time zone database of its own
            asked.append(name)
            return timezone(timedelta(hours=2))

        monkeypatch.setattr(zoneinfo, "ZoneInfo", zone)
        api.answers(page({"id": "1", "timezone": "Europe/Madrid"}), one(id="5"))
        await call(fh.FactorialClock(), employee_id="2", action="clock_out")
        assert api.calls == ["GET /locations/locations", "POST /attendance/shifts/clock_out"]
        assert api.query(0) == {"employee_ids[]": ["2"], "limit": "100"}
        assert asked == ["Europe/Madrid"]
        assert set(api.sent()) == {"employee_id", "now"}
        assert api.sent()["now"].endswith("+02:00")

    @pytest.mark.parametrize("zones", [[], [None], ["Europe/Madrid", "America/Bogota"], ["Not/AZone"]])
    async def test_without_a_time_zone_the_time_has_to_be_given(self, api: Factorial, zones: list[Any]) -> None:
        api.answers(page(*({"id": "1", "timezone": zone} for zone in zones)))
        with pytest.raises(ValueError, match="Give the time in 'at'"):
            await call(fh.FactorialClock(), employee_id="2", action="clock_in")
        assert api.calls == ["GET /locations/locations"]

    async def test_a_break(self, api: Factorial) -> None:
        api.answers(one(201, id="5"))
        await call(
            fh.FactorialCreateShift(),
            employee_id="2",
            clock_in="2026-06-23T23:30:00Z",
            clock_out="2026-06-24T00:00:00Z",
            is_break=True,
            break_configuration_id="4",
        )
        sent = api.sent()
        assert (sent["workable"], sent["date"]) == (False, "2026-06-23")
        assert sent["time_settings_break_configuration_id"] == "4"


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

LINK = "https://storage.example.com/document.pdf?signature=made-up-signature"


class TestDocuments:
    async def test_download(self, api: Factorial) -> None:
        api.answers(
            one(id="1", filename="document.pdf", file_size=1024, extension="pdf"),
            httpx.Response(200, json=[{"id": "1", "url": LINK}]),
            httpx.Response(302, headers={"location": "https://cdn.example.com/x"}),
            httpx.Response(200, content=b"%PDF-1.4"),
        )
        file = await call(fh.FactorialDownloadDocument(), document_id="1")
        assert isinstance(file, File)
        assert file.read() == b"%PDF-1.4"
        assert file.__content_type__ == "application/pdf"
        assert api.calls[:2] == ["GET /documents/documents/1", "POST /documents/download_urls/bulk_create"]
        assert api.sent(1) == {"ids": ["1"]}
        for request in api.requests[2:]:
            assert KEY not in str(request.headers.raw)

    @pytest.mark.parametrize(
        ("replies", "message"),
        [
            ([httpx.Response(403)], r"HTTP 403"),
            ([httpx.ConnectError(f"failed for {LINK}")], "ConnectError"),
            ([httpx.Response(302, headers={"location": "http://storage.example.com/x"})], "not HTTPS"),
            ([httpx.Response(302, headers={"location": LINK}) for _ in range(4)], "too many redirects"),
        ],
        ids=["refused", "unreachable", "insecure", "loop"],
    )
    async def test_a_failed_download_does_not_show_the_link(
        self, api: Factorial, replies: list[Reply], message: str
    ) -> None:
        api.answers(one(id="1", filename="document.pdf"), httpx.Response(200, json=[{"id": "1", "url": LINK}]))
        api.answers(*replies)
        with pytest.raises(FactorialError, match=message) as caught:
            await call(fh.FactorialDownloadDocument(), document_id="1")
        assert "signature" not in str(caught.value)

    async def test_big_files_are_refused(self, api: Factorial, monkeypatch: pytest.MonkeyPatch) -> None:
        api.answers(one(id="1", file_size=21 * 1024 * 1024))
        with pytest.raises(ValueError, match="20 MB"):
            await call(fh.FactorialDownloadDocument(), document_id="1")
        assert len(api.requests) == 1
        monkeypatch.setattr(fh, "_MAX_FILE_BYTES", 4)
        api.answers(
            one(id="1"), httpx.Response(200, json=[{"id": "1", "url": LINK}]), httpx.Response(200, content=b"12345")
        )
        with pytest.raises(FactorialError, match="20 MB"):
            await call(fh.FactorialDownloadDocument(), document_id="1")

    async def test_no_link(self, api: Factorial) -> None:
        api.answers(one(id="1"), httpx.Response(200, json=[]))
        with pytest.raises(FactorialError, match="no link to document 1"):
            await call(fh.FactorialDownloadDocument(), document_id="1")

    async def test_upload(self, api: Factorial) -> None:
        api.answers(
            page({"id": "2", "access_id": "102"}, {"id": "3", "access_id": "103"}),
            page({"company_id": "1"}),
            one(201, id="9", filename="contract.pdf", signature_status="pending"),
        )
        uploaded = await call(
            fh.FactorialUploadDocument(),
            file=File(b"%PDF-1.4", extension=".pdf"),
            filename="contract.pdf",
            author_employee_id="2",
            employee_id="3",
            folder_id="10",
            signee_employee_ids=["3"],
        )
        assert uploaded == {"id": "9", "filename": "contract.pdf", "signature_status": "pending"}
        assert api.calls == ["GET /employees/employees", "GET /api_public/credentials", "POST /documents/documents"]
        assert api.query(0) == {"ids[]": ["2", "3"], "only_active": "false", "only_managers": "false", "limit": "100"}
        assert multipart(api.requests[-1]) == {
            "public": "false",
            "space": "employee_my_documents",
            "is_pending_assignment": "false",
            "request_esignature": "true",
            "author_id": "102",
            "company_id": "1",
            "employee_id": "3",
            "folder_id": "10",
            "file_filename": "contract.pdf",
            "signee_ids[]": "103",
            "file": "%PDF-1.4",
        }

    async def test_upload_without_signatures(self, api: Factorial) -> None:
        """No signees is an empty list, which a form can only say by leaving the field out, as the official SDKs do."""
        api.answers(page({"id": "2", "access_id": "102"}), page({"company_id": "1"}), one(201, id="9"))
        await call(
            fh.FactorialUploadDocument(),
            file=File(b"x", extension=".pdf"),
            filename="rules.pdf",
            author_employee_id="2",
            space="company_public",
        )
        assert multipart(api.requests[-1]) == {
            "public": "false",
            "space": "company_public",
            "is_pending_assignment": "false",
            "request_esignature": "false",
            "author_id": "102",
            "company_id": "1",
            "file_filename": "rules.pdf",
            "file": "x",
        }

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({}, "Give employee_id"),
            ({"employee_id": "3", "space": "company_public"}, "Give employee_id"),
            ({"employee_id": "3", "filename": "contract"}, "extension"),
            ({"employee_id": "3", "filename": "../contract.pdf"}, "without folders"),
            ({"employee_id": "3", "file": File(b"", extension=".pdf")}, "empty"),
        ],
    )
    async def test_refused_uploads(self, api: Factorial, arguments: dict[str, Any], message: str) -> None:
        given = {"file": File(b"x", extension=".pdf"), "filename": "contract.pdf", "author_employee_id": "2"}
        with pytest.raises(ValueError, match=message):
            await call(fh.FactorialUploadDocument(), **{**given, **arguments})
        assert not api.requests


def multipart(request: httpx.Request) -> dict[str, str]:
    """The parts of a multipart body, by name."""
    boundary = request.headers["content-type"].split("boundary=")[1]
    parts = {}
    for part in request.content.decode().split(f"--{boundary}")[1:-1]:
        head, _, body = part.partition("\r\n\r\n")
        parts[head.split('name="')[1].split('"')[0]] = body.removesuffix("\r\n")
    return parts


# ---------------------------------------------------------------------------
# Expenses, tasks and recruiting
# ---------------------------------------------------------------------------


class TestExpenses:
    async def test_amounts_say_they_are_cents(self, api: Factorial) -> None:
        api.answers(
            page({"id": "1", "type": "expense", "amount": 1250, "currency": "EUR", "reimbursable_amount": 1000})
        )
        [expense] = (await call(fh.FactorialListExpenses()))["items"]
        assert expense == {
            "id": "1",
            "type": "expense",
            "amount_in_cents": 1250,
            "currency": "EUR",
            "reimbursable_amount_in_cents": 1000,
        }

    @pytest.mark.parametrize(
        ("link", "resource"), [("expense_id", "expenses"), ("mileage_id", "mileages"), ("per_diem_id", "per_diems")]
    )
    async def test_detail(self, api: Factorial, link: str, resource: str) -> None:
        files = [{"id": "1", "filename": "receipt.pdf", "url": LINK, "download_url": LINK}]
        detail = {"id": "4", "merchant_name": "Example Merchant", "access_token": "opens-it", "files": files}
        api.answers(one(id="1", amount=1000, **{link: "4"}), one(**detail))
        found = await call(fh.FactorialGetExpense(), expense_id="1")
        assert api.calls == ["GET /expenses/expensables/1", f"GET /expenses/{resource}/4"]
        assert found == {
            "id": "1",
            "amount_in_cents": 1000,
            "detail": {"merchant_name": "Example Merchant"},
            "files": ["receipt.pdf"],
        }

    async def test_mark_paid(self, api: Factorial) -> None:
        api.answers(httpx.Response(200, json=[{"id": "1", "status": "paid", "amount": 1000}]))
        found = await call(fh.FactorialMarkExpensesPaid(), expense_ids=["1"])
        assert found == {"items": [{"id": "1", "status": "paid"}]}


class TestTasks:
    PEOPLE = ({"id": "2", "access_id": "102"}, {"id": "3", "access_id": "103"})

    async def test_assignees_are_given_by_employee_id(self, api: Factorial) -> None:
        api.answers(page(*reversed(self.PEOPLE)), one(201, id="1", assignee_ids=["102", "103"]))
        task = await call(fh.FactorialCreateTask(), name="Review", assignee_employee_ids=["2", "3", "2"])
        assert api.sent()["assignee_ids"] == ["102", "103"]
        assert task == {"id": "1", "assignee_access_ids": ["102", "103"]}

    async def test_update(self, api: Factorial) -> None:
        api.answers(page(*self.PEOPLE), one(id="1"))
        await call(fh.FactorialUpdateTask(), task_id="1", assignee_employee_ids=["3"])
        assert api.sent() == {"id": "1", "assignee_ids": ["103"]}

    async def test_filter(self, api: Factorial) -> None:
        api.answers(page(*self.PEOPLE), page())
        await call(fh.FactorialListTasks(), assignee_employee_id="3")
        assert api.query() == {"assignee_id": "103", "limit": "25"}

    async def test_somebody_without_access(self, api: Factorial) -> None:
        api.answers(page({"id": "2", "access_id": None}))
        with pytest.raises(ValueError, match="no access to Factorial of their own: 2, 9"):
            await call(fh.FactorialCreateTask(), name="Review", assignee_employee_ids=["2", "9"])
        assert api.calls == ["GET /employees/employees"]


class TestRecruiting:
    async def test_long_texts_are_optional(self, api: Factorial) -> None:
        posting = {"id": "1", "title": "Designer", "description": "Long text"}
        application = {"id": "8", "qualified": True, "cover_letter": "Long text", "cv": {"url": LINK}}
        api.answers(page(posting), page(posting), page(application), page(application))
        [short] = (await call(fh.FactorialListJobPostings()))["items"]
        [long] = (await call(fh.FactorialListJobPostings(), include_descriptions=True))["items"]
        assert (short, long) == ({"id": "1", "title": "Designer"}, posting)
        [short] = (await call(fh.FactorialListApplications()))["items"]
        [long] = (await call(fh.FactorialListApplications(), include_cover_letters=True))["items"]
        assert short == {"id": "8", "qualified": True}
        assert long == {**short, "cover_letter": "Long text"}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class TestErrors:
    @pytest.mark.parametrize(
        ("reply", "message"),
        [
            (one(401, errors=None), r"refused the API key\. Check api_key"),
            (one(403, error="Forbidden"), "may not do that with leave 7: Forbidden.*plan"),
            (one(404, message="Not found"), "did not find leave 7, or this login cannot see it: Not found"),
            (one(410), "no longer serves version 2026-10-01.*Update timbal"),
            (one(422, code="overlap", errors={"start_on": ["is taken"]}), r"\(HTTP 422\): overlap; start_on: is taken"),
            (one(400, errors=[{"message": "bad", "field": "x"}]), "bad; field: x"),
            (httpx.Response(400, text="<html>"), "no reason given"),
            (httpx.Response(302, headers={"location": "https://elsewhere.example.com"}), "not sent anywhere else"),
            (one(429), r"too many requests\. Wait a minute before trying again\. Nothing was changed"),
            (httpx.Response(429, headers={"retry-after": "12"}), "Wait 12 s"),
            (one(500), r"failed \(HTTP 500\)\. The change to leave 7 may have been made"),
            (httpx.Response(200, text="<html>Welcome</html>"), "not JSON. The change to leave 7 may have been made"),
        ],
    )
    async def test_a_write_is_never_repeated(self, api: Factorial, reply: httpx.Response, message: str) -> None:
        api.answers(reply)
        with pytest.raises(FactorialError, match=message) as caught:
            await call(fh.FactorialApproveLeave(), leave_id="7")
        assert caught.value.status == reply.status_code
        assert len(api.requests) == 1
        assert not api.pauses

    @pytest.mark.parametrize("arguments", [{"token": "a-token"}])
    async def test_a_missing_scope(self, api: Factorial, arguments: dict[str, str]) -> None:
        api.answers(one(403), one(403))
        with pytest.raises(FactorialError, match="scope 'time_off', and write"):
            await call(fh.FactorialApproveLeave(**arguments), leave_id="7")
        with pytest.raises(FactorialError, match="scope 'recruitment', and the employee"):
            await call(fh.FactorialListCandidates(**arguments))

    async def test_a_read_is_tried_again(self, api: Factorial) -> None:
        api.answers(one(503), httpx.Response(429, headers={"retry-after": "7"}), page({"id": "1"}))
        assert (await call(fh.FactorialListTeams()))["count"] == 1
        assert api.pauses == [2, 7]

    async def test_a_read_gives_up(self, api: Factorial) -> None:
        api.answers(one(503), one(503), one(503, message="Down"))
        with pytest.raises(FactorialError, match=r"failed \(HTTP 503\): Down\.$"):
            await call(fh.FactorialListTeams())
        assert api.pauses == [2, 4]

    async def test_a_long_wait_is_left_to_the_caller(self, api: Factorial) -> None:
        api.answers(httpx.Response(429, headers={"retry-after": "600"}))
        with pytest.raises(FactorialError, match=r"Wait 600 s before trying again\.$"):
            await call(fh.FactorialListTeams())
        assert not api.pauses

    async def test_the_connection_fails_on_a_read(self, api: Factorial) -> None:
        api.answers(httpx.ConnectError("refused"), page())
        await call(fh.FactorialListTeams())
        api.answers(httpx.ReadTimeout(""))
        with pytest.raises(FactorialError, match=r"Could not reach Factorial \(ReadTimeout\)\.$"):
            await call(fh.FactorialListTeams())

    @pytest.mark.parametrize(
        ("failure", "unsure"),
        [(httpx.ReadTimeout(""), True), (httpx.ConnectTimeout(""), False), (httpx.ConnectError("refused"), False)],
        ids=["read timeout", "connect timeout", "refused"],
    )
    async def test_a_write_that_may_have_been_made_says_so(
        self, api: Factorial, failure: Exception, unsure: bool
    ) -> None:
        api.answers(failure)
        with pytest.raises(FactorialError) as caught:
            await call(fh.FactorialDeleteShift(), shift_id="5")
        assert ("may have been made" in str(caught.value)) is unsure
        assert len(api.requests) == 1

    async def test_long_messages_are_cut(self, api: Factorial) -> None:
        api.answers(one(400, message="x" * 5_000))
        with pytest.raises(FactorialError) as caught:
            await call(fh.FactorialListTeams())
        assert len(str(caught.value)) < 1_100

    async def test_a_deletion_may_answer_nothing(self, api: Factorial) -> None:
        api.answers(httpx.Response(204))
        assert await call(fh.FactorialDeleteLeave(), leave_id="7") == {"id": "7", "deleted": True}


class TestTheLoginStaysOut:
    """Whole runs, as an agent makes them: what is stored, logged and shown."""

    @pytest.mark.parametrize("login", [{"api_key": KEY}, {"token": KEY}], ids=["key", "token"])
    @pytest.mark.parametrize(
        "reply",
        [
            page({"id": "1", "name": "Engineering"}),
            one(401, message=f"Invalid credential {KEY}"),
            httpx.Response(302, headers={"location": f"https://elsewhere.example.com/?key={KEY}"}),
            httpx.ReadTimeout(f"failed with {KEY}"),
        ],
        ids=["success", "refused", "redirect", "unreachable"],
    )
    async def test_run(
        self,
        api: Factorial,
        login: dict[str, str],
        reply: Reply,
        caplog: pytest.LogCaptureFixture,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        caplog.set_level(logging.DEBUG)
        provider = InMemoryTracingProvider.configured(_storage={})
        api.answers(reply)
        output = await fh.FactorialListTeams(**login, tracing_provider=provider)().collect()
        assert len(api.requests) == 1
        [trace] = provider._storage.values()
        [span] = trace.values()
        out, err = capfd.readouterr()
        shown = (output.model_dump_json(), json.dumps(span.model_dump(), default=str), caplog.text, out, err)
        for text in shown:
            assert KEY not in text

    async def test_a_refresh_that_fails(self, api: Factorial) -> None:
        api.answers(one(400, error="bad refresh a-refresh of app-secret"))
        with pytest.raises(FactorialError) as caught:
            await call(fh.FactorialListTeams(refresh_token="a-refresh", **OAUTH))
        assert "a-refresh" not in str(caught.value)
        assert "app-secret" not in str(caught.value)
