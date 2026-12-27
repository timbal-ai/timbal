"""Factorial HR tools: people, contracts, time off, attendance, documents, expenses, tasks and recruiting.

They call the public API (https://apidoc.factorialhr.com) in version ``2026-10-01``. Factorial releases a version
every quarter and supports it for a year, so this one has to be replaced before October 2027. Versions older than
``2026-07-01`` stop answering on 15 January 2027: they returned ids as numbers, and ids are now text of any length.

Connection, the first source that holds a login wins:

- Tool fields: ``token``; ``refresh_token`` or ``token_file``, with ``client_id`` and ``client_secret``; ``api_key``.
- ``Integration("factorial")`` credentials: ``token`` (OAuth) or ``api_key``.
- Env ``FACTORIAL_TOKEN``, ``FACTORIAL_REFRESH_TOKEN``, ``FACTORIAL_TOKEN_FILE``, ``FACTORIAL_CLIENT_ID``,
  ``FACTORIAL_CLIENT_SECRET`` and ``FACTORIAL_API_KEY``, read only without an integration, so a server's settings
  never complete someone else's connection.

Within a source OAuth goes before the key. An API key reaches everything in the company and cannot be narrowed. An
OAuth token is limited to the scopes of its application and, for a user token, to what that employee may see. OAuth
tokens last an hour and each refresh replaces the refresh token too, so without the platform point ``token_file`` at
a file that keeps the newest one.

``environment`` (field, integration or env ``FACTORIAL_ENVIRONMENT``) picks ``production`` or ``demo``. The login goes
to the server of that environment only. Neither is an argument of a tool, and redirects are not followed.

What the API does that these tools hide or guard against, from its reference and its official SDK
(https://github.com/factorialco/factorial-api-sdks):

- Some lists are not paginated, attendance shifts among them: the whole list comes back. Here every list is cut to
  ``limit`` and has a ``next_cursor``.
- A task or a document names people by ``access_id``, not by employee id. These tools take employee ids and look the
  other up.
- A leave created without a last day never ends. Here it lasts one day unless told otherwise.
- Null fields are ones without a value, or that the login may not see. They are left out.

Personal data an agent rarely needs (bank account, national id, home address, salary...) is not returned unless the
tool is built with ``include_sensitive=True``.

Reading tools declare ``read_only``. The others change the company's data, except the download of a document, which
only creates a temporary link.
"""

import asyncio
import mimetypes
import os
import re
from datetime import date, datetime, timedelta
from pathlib import PurePath
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple

from pydantic import AfterValidator, BeforeValidator, Field, SecretStr, StringConstraints

from ..core.tool import Tool
from ..errors import CredentialNotAvailable
from ..platform.integrations import Integration
from ..types.file import File
from . import _oauth_store

if TYPE_CHECKING:
    import httpx

_PROVIDER = "Factorial HR"
_VERSION = "2026-10-01"

#: Environment -> (API server, OAuth token endpoint).
_SERVERS = {
    "production": ("https://api.factorialhr.com", "https://id.factorialhr.com/api/oauth/token"),
    "demo": ("https://api.eu2.demo.factorial.dev", "https://id.eu2.demo.factorial.dev/api/oauth/token"),
}

#: OAuth scope of each group of resources, to say which one is missing.
_SCOPES = {
    "ats": "recruitment",
    "attendance": "time_tracking",
    "companies": "company_legal_entities",
    "contracts": "contracts",
    "documents": "documents",
    "employees": "employees",
    "expenses": "expenses",
    "holidays": "company_holidays",
    "job_catalog": "job_catalog",
    "locations": "company_locations",
    "shift_management": "shift_management",
    "tasks": "tasks",
    "teams": "employees",
    "timeoff": "time_off",
}

_MAX_MESSAGE = 1_000
_MAX_FILE_BYTES = 20 * 1024 * 1024
_RETRIES = 2
_LONGEST_WAIT = 30.0
_MOST_PAGES = 20

_LOGINS = ("token", "refresh_token", "token_file", "api_key")
_SETTINGS = (*_LOGINS, "client_id", "client_secret", "environment")

#: Amounts the API returns in cents without saying so in their name.
_IN_CENTS = frozenset({"amount", "reimbursable_amount", "salary_amount"})

#: Hundredths of an hour, a day or a percentage, and the name of the plain value.
_HUNDREDTHS = {
    "disability_percentage_cents": "disability_percentage",
    "hours_amount_in_cents": "hours",
    "max_days_in_cents": "max_days",
    "min_days_in_cents": "min_days",
    "working_time_percentage_in_cents": "working_time_percentage",
}

_EMPLOYEE_FIELDS = (
    "id",
    "access_id",
    "full_name",
    "preferred_name",
    "email",
    "phone_number",
    "company_identifier",
    "active",
    "terminated_on",
    "manager_id",
    "timeoff_manager_id",
    "location_id",
    "legal_entity_id",
)
_EMPLOYEE_DETAILS = (
    *_EMPLOYEE_FIELDS,
    "first_name",
    "last_name",
    "pronouns",
    "login_email",
    "communications_email",
    "company_id",
    "default_work_area_id",
    "seniority_calculation_date",
    "is_terminating",
    "attendable",
    "created_at",
    "updated_at",
)
_EMPLOYEE_SENSITIVE = (
    "birth_name",
    "gender",
    "birthday_on",
    "age_number",
    "birthplace",
    "country_of_birth",
    "nationality",
    "identifier",
    "identifier_type",
    "identifier_expiration_date",
    "social_security_number",
    "disability_percentage_cents",
    "address_line_1",
    "address_line_2",
    "postal_code",
    "city",
    "state",
    "country",
    "personal_email",
    "contact_name",
    "contact_number",
    "bank_number",
    "bank_number_format",
    "swift_bic",
    "termination_type_description",
    "termination_reason_type",
    "termination_reason",
    "termination_observations",
)
_CONTRACT_FIELDS = (
    "id",
    "employee_id",
    "contracts_contract_id",
    "job_title",
    "job_catalog_tree_node_uuid",
    "effective_on",
    "starts_on",
    "ends_on",
    "country",
    "has_payroll",
    "has_trial_period",
    "trial_period_ends_on",
    "working_hours",
    "working_hours_frequency",
    "working_week_days",
    "working_time_percentage_in_cents",
    "bank_holiday_treatment",
    "maximum_weekly_hours",
    "max_legal_yearly_hours",
    "es_has_teleworking_contract",
    "updated_at",
)
_CONTRACT_SENSITIVE = ("salary_amount", "salary_currency", "salary_frequency")
_TEAM_FIELDS = ("id", "name", "description", "parent_team_id", "lead_ids", "employee_ids")
_LOCATION_FIELDS = (
    "id",
    "name",
    "main",
    "timezone",
    "address_line_1",
    "address_line_2",
    "postal_code",
    "city",
    "state",
    "country",
    "phone_number",
)
_LEGAL_ENTITY_FIELDS = ("id", "legal_name", "tin", "country", "currency", "city", "company_id")
_JOB_FIELDS = ("uuid", "type", "name", "job_catalog_title", "description", "ancestor_uuid")
_LEAVE_TYPE_FIELDS = (
    "id",
    "name",
    "translated_name",
    "identifier",
    "description",
    "active",
    "payable",
    "workable",
    "approval_required",
    "details_required",
    "attachment",
    "is_attachment_mandatory",
    "allow_endless",
    "half_days_units_enabled",
    "min_days_in_cents",
    "max_days_in_cents",
    "allowance_ids",
)
_LEAVE_FIELDS = (
    "id",
    "employee_id",
    "employee_full_name",
    "leave_type_id",
    "leave_type_name",
    "start_on",
    "finish_on",
    "half_day",
    "start_time",
    "hours_amount_in_cents",
    "days_taken",
    "description",
    "reason",
    "created_at",
    "updated_at",
)
_BALANCE_FIELDS = (
    "employee_id",
    "allowance_id",
    "available_days",
    "total",
    "used_days",
    "outstanding_units",
    "total_accrued_units",
    "policy_allowance",
    "accumulated_carry_over",
    "used_carry_over",
    "incidences",
)
_HOLIDAY_FIELDS = ("id", "date", "summary", "description", "half_day", "location_id")
_SHIFT_FIELDS = (
    "id",
    "employee_id",
    "date",
    "reference_date",
    "clock_in",
    "clock_out",
    "minutes",
    "workable",
    "half_day",
    "location_type",
    "workplace_id",
    "time_settings_break_configuration_id",
    "in_source",
    "out_source",
    "observations",
    "updated_at",
)
_OPEN_SHIFT_FIELDS = (
    "id",
    "employee_id",
    "date",
    "reference_date",
    "clock_in",
    "status",
    "workable",
    "automatic_clock_in",
    "location_type",
    "workplace_id",
    "time_settings_break_configuration_id",
)
_WORKED_FIELDS = (
    "employee_id",
    "date",
    "day_type",
    "time_unit",
    "minutes",
    "tracked_minutes",
    "multiplied_minutes",
    "pending_minutes",
)
_EXPECTED_FIELDS = (
    "employee_id",
    "date",
    "time_unit",
    "minutes",
    "expected_minutes",
    "regular_minutes",
    "overtime_minutes",
    "estimated_half_days",
    "source",
)
_PLANNED_FIELDS = (
    "id",
    "employee_id",
    "name",
    "state",
    "start_at",
    "end_at",
    "local_start_at",
    "local_end_at",
    "timezone",
    "location_id",
    "locations_work_area_id",
    "extra_hours",
    "notes",
)
_DOCUMENT_FIELDS = (
    "id",
    "filename",
    "content_type",
    "file_size",
    "employee_id",
    "folder_id",
    "leave_id",
    "space",
    "public",
    "signature_status",
    "created_at",
    "updated_at",
    "deleted_at",
)
_FOLDER_FIELDS = ("id", "name", "space", "active", "parent_folder_id")
_EXPENSE_FIELDS = (
    "id",
    "type",
    "employee_id",
    "reporter_id",
    "group_id",
    "status",
    "effective_on",
    "description",
    "amount",
    "currency",
    "reimbursable_amount",
    "reimbursable_currency",
    "reimbursement_method",
    "legal_entity_id",
    "project_id",
    "cost_center_ids",
    "paid_at",
)
_EXPENSE_DETAILS = (
    "merchant_name",
    "user_merchant",
    "merchant_tin",
    "document_type",
    "document_number",
    "category",
    "subcategory",
    "creation_type",
    "payment",
    "payment_method",
    "exchange_rate",
    "taxes",
    "mileage",
    "units",
    "rate",
    "rate_measurement_unit",
    "round_trip",
    "trip_name",
    "from",
    "to",
    "start_date",
    "end_date",
)
_TASK_FIELDS = (
    "id",
    "name",
    "content",
    "status",
    "due_on",
    "assignee_ids",
    "author_employee_id",
    "completed_at",
    "created_at",
    "updated_at",
)
_JOB_POSTING_FIELDS = (
    "id",
    "title",
    "status",
    "category",
    "contract_type",
    "workplace_type",
    "schedule_type",
    "team_id",
    "location_id",
    "legal_entity_id",
    "salary_from_amount_in_cents",
    "salary_to_amount_in_cents",
    "salary_period",
    "hide_salary",
    "url",
    "published_at",
    "created_at",
)
_CANDIDATE_FIELDS = (
    "id",
    "full_name",
    "email",
    "phone_number",
    "personal_url",
    "ats_job_posting_ids",
    "score",
    "talent_pool",
    "consent_to_talent_pool",
    "consent_expiration_date",
    "medium",
    "source_id",
    "inactive_since",
    "created_at",
    "updated_at",
)
_APPLICATION_FIELDS = (
    "id",
    "ats_candidate_id",
    "ats_job_posting_id",
    "ats_application_phase_id",
    "qualified",
    "ats_rejection_reason_id",
    "rating_average",
    "phone",
    "medium",
    "source_id",
    "employee_id",
    "created_at",
)
_PHASE_FIELDS = ("id", "ats_job_posting_id", "name", "phase_type", "position", "active_applications_count")
_REJECTION_FIELDS = ("id", "reason", "decision_maker")


class FactorialError(ValueError):
    """Factorial refused a request, or could not be reached."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class _RefreshRefused(FactorialError):
    """The refresh token is spent, expired or revoked."""


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def _day(value: str) -> str:
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError:
        raise ValueError(f"{value!r} is not a date. Use YYYY-MM-DD.") from None


def _moment(value: str) -> str:
    try:
        moment = datetime.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(f"{value!r} is not a time. Use YYYY-MM-DDTHH:MM:SS+HH:MM.") from None
    if moment.tzinfo is None:
        raise ValueError(f"{value!r} has no UTC offset. Add the one of the employee's workplace, such as +02:00.")
    return moment.isoformat()


#: Ids are text. A model often writes them as numbers, which mean the same.
_Id = Annotated[
    str,
    BeforeValidator(lambda value: str(value) if type(value) is int else value),
    StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$"),
]
_Ids = Annotated[list[_Id], Field(min_length=1, max_length=100)]
_Day = Annotated[str, AfterValidator(_day)]
_Moment = Annotated[str, AfterValidator(_moment)]
_Cursor = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9+/=_:-]{1,256}$")]
_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_LocationType = Literal["office", "business_trip", "work_from_home"]
_HalfDay = Literal["beginning_of_day", "end_of_day"]
_TaskStatus = Literal["todo", "in_progress", "done", "discarded"]


def _limit() -> Any:
    return Field(25, ge=1, le=100, description="Records to return.")


def _cursor() -> Any:
    return Field(None, description="next_cursor of the previous page, with the same filters.")


def _identifier(what: str) -> Any:
    return Field(..., description=f"Id of the {what}.")


def _employees(what: str = "Only those of these employees, by employee id.") -> Any:
    return Field(None, description=what)


def _ordered(start: str | None, end: str | None) -> None:
    if start is not None and end is not None and start > end:
        raise ValueError(f"The dates are the wrong way round: {start} is after {end}.")


def _window(start: str, end: str, employee_ids: list[str] | None) -> None:
    """Refuse a range that would download the attendance of a whole company for months."""
    _ordered(start, end)
    longest = 366 if employee_ids else 31
    if (date.fromisoformat(end) - date.fromisoformat(start)).days >= longest:
        hint = "" if employee_ids else " Give employee_ids for up to a year."
        raise ValueError(f"The range is too long: at most {longest} days.{hint}")


def _given(**values: Any) -> dict[str, Any]:
    return {name: value for name, value in values.items() if value is not None}


def _changes(**values: Any) -> dict[str, Any]:
    given = _given(**values)
    if not given:
        raise ValueError("Nothing to change: give at least one field.")
    return given


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------


class _Login(NamedTuple):
    server: str
    kind: Literal["api_key", "token"]
    secret: str
    renewable: bool

    def __repr__(self) -> str:
        return f"_Login({self.server}, {self.kind})"

    @property
    def headers(self) -> dict[str, str]:
        login = {"x-api-key": self.secret} if self.kind == "api_key" else {"Authorization": f"Bearer {self.secret}"}
        return {"Accept": "application/json", **login}


def _setting(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    return (str(value).strip() or None) if value is not None else None


def _no_login(*, replaceable: bool) -> ValueError:
    error = CredentialNotAvailable(
        _PROVIDER, missing=["api_key or token"], env_vars=["FACTORIAL_API_KEY", "FACTORIAL_TOKEN"]
    )
    # That error lets the platform run the tool with a connection of its own: never when this one names an
    # integration or an environment, which would then be another company's data.
    return error if replaceable else ValueError(str(error))


async def _log_in(tool: Any, *, rejected: str | None = None) -> _Login | None:
    """The login of this tool. With `rejected`, a token Factorial just refused, a new one, or None if there is none."""
    own = {name: _setting(getattr(tool, name)) for name in _SETTINGS}
    linked = isinstance(tool.integration, Integration)
    shared: dict[str, str | None]
    if linked:
        holds = await tool.integration.resolve() or {}
        shared = {name: _setting(holds.get(name)) for name in ("token", "api_key", "environment")}
        shared["token"] = shared["token"] or _setting(holds.get("access_token"))
    else:
        shared = {name: _setting(os.getenv(f"FACTORIAL_{name.upper()}")) for name in _SETTINGS}

    environment = own["environment"] or shared["environment"] or "production"
    if environment not in _SERVERS:
        raise ValueError(f"The Factorial environment must be 'production' or 'demo', not {environment!r}.")
    server, token_url = _SERVERS[environment]

    source = own if any(own[name] for name in _LOGINS) else shared
    token, refresh_token, token_file = source["token"], source.get("refresh_token"), source.get("token_file")
    client_id = source.get("client_id") or shared.get("client_id")
    can_refresh = bool((refresh_token or token_file) and client_id)
    if token and token != rejected:
        return _Login(server, "token", token, can_refresh or (linked and source is shared))
    if can_refresh:
        client_secret = source.get("client_secret") or shared.get("client_secret")
        access = await _refreshed(token_url, str(client_id), client_secret, refresh_token, token_file, rejected)
        return _Login(server, "token", access, True)
    if rejected:
        return None  # never fall back from a refused token to a key, which sees more
    if refresh_token or token_file:
        raise ValueError(
            "A Factorial refresh token also needs client_id, and client_secret if the application has one."
        )
    if source["api_key"]:
        return _Login(server, "api_key", source["api_key"], False)
    raise _no_login(replaceable=not linked and not (own["environment"] or shared["environment"]))


async def _refreshed(
    token_url: str,
    client_id: str,
    client_secret: str | None,
    refresh_token: str | None,
    token_file: str | None,
    rejected: str | None,
) -> str:
    """An access token from the refresh token, keeping the new refresh token that comes with it."""
    path = os.path.abspath(token_file) if token_file else None

    async def exchange(candidate: str) -> dict[str, Any]:
        import httpx

        form = {"grant_type": "refresh_token", "refresh_token": candidate, "client_id": client_id}
        if client_secret:
            form["client_secret"] = client_secret
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
                response = await client.post(token_url, data=form, headers={"Accept": "application/json"})
        except httpx.RequestError as exc:
            raise FactorialError(f"Could not reach Factorial to renew the token ({type(exc).__name__}).") from None
        body = _json(response)
        if response.status_code < 300 and isinstance(body, dict) and body.get("access_token"):
            return body
        code = str(body.get("error")) if isinstance(body, dict) and body.get("error") else "no reason given"
        for secret in (candidate, client_secret):
            code = code.replace(secret, "[credential]") if secret else code
        message = f"Factorial did not renew the token (HTTP {response.status_code}): {code[:200]}."
        if code == "invalid_grant":
            raise _RefreshRefused(f"{message} The refresh token is spent or revoked: sign in again.", status=400)
        raise FactorialError(f"{message} Check client_id and client_secret.", status=response.status_code)

    return await _oauth_store.refreshed_access_token(
        key=_oauth_store.cache_key("factorial", token_url, client_id, path or refresh_token or ""),
        owner={"provider": "factorial", "token_url": token_url, "client_id": client_id},
        refresh_token=refresh_token,
        token_file=path,
        exchange=exchange,
        is_refused=lambda exc: isinstance(exc, _RefreshRefused),
        rejected=rejected,
    )


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


def _json(response: "httpx.Response") -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _reported(body: Any) -> str:
    """What Factorial says went wrong. Its reference does not describe error bodies, so any usual form is read."""
    found: list[str] = []

    def collect(value: Any, label: str = "") -> None:
        if isinstance(value, dict):
            for name, part in value.items():
                plain = name in ("errors", "error", "message", "messages", "detail", "code", "base")
                collect(part, label if plain else str(name))
        elif isinstance(value, list):
            for part in value:
                collect(part, label)
        elif value not in (None, "") and not isinstance(value, bool):
            found.append(f"{label}: {value}" if label else str(value))

    if isinstance(body, dict):
        collect({name: body[name] for name in ("code", "error", "message", "errors", "detail") if name in body})
    return "; ".join(dict.fromkeys(found))


async def _pause(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _wait(response: "httpx.Response | None", attempt: int) -> float:
    """Seconds before the next try: what Factorial asks for, or the 2, 4... its documentation recommends."""
    asked = response.headers.get("retry-after", "") if response is not None else ""
    return float(asked) if re.fullmatch(r"\d+(\.\d+)?", asked) else 2.0 ** (attempt + 1)


class _Api:
    """Factorial with the login of one tool call. A token that expires meanwhile is replaced once."""

    def __init__(self, tool: Any, login: _Login) -> None:
        self._tool = tool
        self._login = login
        self._renewed = False

    @classmethod
    async def open(cls, tool: Any) -> "_Api":
        login = await _log_in(tool)
        assert login is not None  # only a rejected token gives None
        return cls(tool, login)

    async def get(self, path: str, what: str, params: list[tuple[str, str]] | None = None) -> Any:
        return await self.request("GET", path, what, params=params)

    async def write(self, method: str, path: str, what: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make a change and return the record it answers with."""
        return _record(await self.request(method, path, what, json=body))

    async def request(self, method: str, path: str, what: str, *, changes: bool | None = None, **content: Any) -> Any:
        """One request. What changes nothing is tried again when it fails for a moment, a change never is."""
        import httpx

        changes = method != "GET" if changes is None else changes
        url = f"{self._login.server}/api/{_VERSION}/resources/{path}"
        attempt = 0
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
            while True:
                try:
                    response = await client.request(method, url, headers=self._login.headers, **content)
                except httpx.RequestError as exc:
                    if not changes and not isinstance(exc, httpx.TimeoutException) and attempt < _RETRIES:
                        await _pause(_wait(None, attempt))
                        attempt += 1
                        continue
                    reason = self._scrub(f"{type(exc).__name__}: {exc}".rstrip(": "))
                    message = f"Could not reach Factorial ({reason})."
                    if changes and not isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
                        message = f"The connection to Factorial failed before it answered ({reason}). {_unsure(what)}"
                    raise FactorialError(message) from None
                status = response.status_code
                if status == 401 and self._login.renewable and not self._renewed:
                    self._renewed = True
                    fresh = await _log_in(self._tool, rejected=self._login.secret)
                    if fresh is not None:
                        self._login = fresh
                        continue
                if not changes and (status == 429 or status >= 500) and attempt < _RETRIES:
                    seconds = _wait(response, attempt)
                    if seconds <= _LONGEST_WAIT:
                        await _pause(seconds)
                        attempt += 1
                        continue
                return self._answer(response, path, what, changes)

    def _scrub(self, text: str) -> str:
        return text.replace(self._login.secret, "[credential]")

    def _answer(self, response: "httpx.Response", path: str, what: str, changes: bool) -> Any:
        """The body of a good answer. Otherwise raise what went wrong, in words that say how to fix it."""
        status, body = response.status_code, _json(response)
        if status < 300:
            if isinstance(body, dict | list):
                return body
            if response.request.method == "DELETE" and not response.content.strip():
                return {}
            message = "What Factorial answered is not JSON."
            raise FactorialError(f"{message} {_unsure(what)}" if changes else message, status=status)

        detail = _reported(body)
        said = f": {detail}" if detail else ""
        if status == 401:
            message = (
                f"Factorial refused the API key{said}. Check api_key, and that it belongs to the environment in use."
                if self._login.kind == "api_key"
                else f"Factorial refused the OAuth token{said}. It lasts an hour: renew it, or sign in again."
            )
        elif status == 403:
            message = f"This login may not do that with {what}{said}. "
            message += (
                f"The OAuth application needs the scope {_SCOPES.get(path.split('/')[0], 'of that resource')!r}"
                f"{', and write to change data' if changes else ''}, and the employee who signed in needs the permission."
                if self._login.kind == "token"
                else "Check that the company's plan includes it."
            )
        elif status == 404:
            message = f"Factorial did not find {what}, or this login cannot see it{said}."
        elif status == 410:
            message = f"Factorial no longer serves version {_VERSION} of its API{said}. Update timbal."
        elif status == 429:
            asked = response.headers.get("retry-after")
            wait = f"Wait {asked} s" if asked and asked.isdigit() else "Wait a minute"
            message = f"Factorial has had too many requests{said}. {wait} before trying again."
            if changes:
                message = f"{message} Nothing was changed."
        elif status >= 500:
            message = f"Factorial failed (HTTP {status}){said}."
            if changes:
                message = f"{message} {_unsure(what)}"
        elif 300 <= status < 400:
            message = "Factorial redirected the request, and the login is not sent anywhere else."
        else:
            message = f"Factorial refused the request about {what} (HTTP {status}): {detail or 'no reason given'}."
        message = self._scrub(message)
        raise FactorialError(message if len(message) <= _MAX_MESSAGE else f"{message[:_MAX_MESSAGE]}...", status=status)


def _unsure(what: str) -> str:
    return f"The change to {what} may have been made: read it before trying again."


def _record(body: Any) -> dict[str, Any]:
    """One record. The reference shows it bare; lists wrap theirs in `data`."""
    inner = body.get("data") if isinstance(body, dict) else body
    if isinstance(inner, list):
        inner = inner[0] if len(inner) == 1 else None
    return inner if isinstance(inner, dict) else body if isinstance(body, dict) else {}


def _records(body: Any, what: str) -> list[dict[str, Any]]:
    rows = body.get("data") if isinstance(body, dict) else body
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise FactorialError(f"Factorial did not answer with a list of {what}.")
    return rows


def _params(filters: dict[str, Any]) -> list[tuple[str, str]]:
    """The query of a request. An empty list would be no filter at all, and return everything."""
    params: list[tuple[str, str]] = []
    for name, value in filters.items():
        if value is None:
            continue
        if isinstance(value, list) and not value:
            raise ValueError(f"The filter {name.removesuffix('[]')} is empty. Leave it out instead.")
        for part in value if isinstance(value, list) else [value]:
            params.append((name, str(part).lower() if isinstance(part, bool) else str(part)))
    return params


def _pick(record: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    """The fields that have a value, with the unit in the name when it is money, and in plain units otherwise."""
    picked: dict[str, Any] = {}
    for name in fields:
        value = record.get(name)
        if value is None:
            continue
        if name in _IN_CENTS:
            picked[f"{name}_in_cents"] = value
        elif name in _HUNDREDTHS and isinstance(value, int | float):
            picked[_HUNDREDTHS[name]] = value / 100
        else:
            picked[name] = value
    return picked


async def _list(
    api: _Api, path: str, fields: tuple[str, ...], limit: int, cursor: str | None, filters: dict[str, Any]
) -> dict[str, Any]:
    """A page of a resource, in the order of the API: by id, so the oldest first."""
    what = path.split("/")[1].replace("_", " ")
    start = 0
    if cursor and cursor.startswith("offset:"):
        if not re.fullmatch(r"offset:\d{1,9}", cursor):
            raise ValueError("That is not a cursor of this tool. Use next_cursor of the previous page.")
        start, cursor = int(cursor.removeprefix("offset:")), None
    body = await api.get(path, what, _params({**filters, "limit": limit, "after_id": cursor}))
    rows = _records(body, what)
    meta = body.get("meta") if isinstance(body, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    total, following = meta.get("total"), None
    if meta.get("has_next_page"):
        following = meta.get("end_cursor")
    elif start or meta.get("paginateable") is False or not meta.get("limit"):
        # The whole list came back, whatever `limit` said.
        total = len(rows)
        rows = rows[start : start + limit]
        following = f"offset:{start + limit}" if start + limit < total else None
    return {
        "items": [_pick(row, fields) for row in rows] if fields else rows,
        "count": len(rows),
        "total": total,
        "has_more": bool(meta.get("has_next_page")) or following is not None,
        "next_cursor": following,
    }


async def _all(api: _Api, path: str, what: str, filters: dict[str, Any]) -> list[dict[str, Any]]:
    """Every record that matches, for lookups that are small by nature. Some resources give 25 per page at most."""
    rows: list[dict[str, Any]] = []
    cursor = None
    for _ in range(_MOST_PAGES):
        body = await api.get(path, what, _params({**filters, "limit": 100, "after_id": cursor}))
        rows += _records(body, what)
        meta = (body.get("meta") if isinstance(body, dict) else None) or {}
        cursor = meta.get("end_cursor") if meta.get("has_next_page") else None
        if cursor is None:
            return rows
    raise FactorialError(f"There are too many {what} to look up. Ask for fewer employees.")


async def _company_id(api: _Api) -> str:
    credentials = _records(await api.get("api_public/credentials", "the connection"), "credentials")
    company = next((row["company_id"] for row in credentials if row.get("company_id")), None)
    if company is None:
        raise FactorialError("Factorial did not say which company this login belongs to.")
    return str(company)


async def _access_ids(api: _Api, employee_ids: list[str]) -> dict[str, str]:
    """Employee id -> access id, which is how tasks and documents name people."""
    wanted = list(dict.fromkeys(employee_ids))
    filters = {"ids[]": wanted, "only_active": False, "only_managers": False}
    rows = await _all(api, "employees/employees", "employees", filters)
    found = {str(row.get("id")): str(row["access_id"]) for row in rows if row.get("access_id")}
    missing = [employee_id for employee_id in wanted if employee_id not in found]
    if missing:
        raise ValueError(f"No such employee, or no access to Factorial of their own: {', '.join(missing)}.")
    return found


async def _local_now(api: _Api, employee_id: str) -> str:
    """The time now where the employee works. Factorial asks for the offset they were in."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    rows = await _all(api, "locations/locations", "workplaces", {"employee_ids[]": [employee_id]})
    zones = {row["timezone"] for row in rows if row.get("timezone")}
    if len(zones) == 1:
        try:
            return datetime.now(ZoneInfo(zones.pop())).replace(microsecond=0).isoformat()
        except (ZoneInfoNotFoundError, ValueError):
            pass
    raise ValueError("The time zone of the employee's workplace is not known. Give the time in 'at', with its offset.")


def _leave(record: dict[str, Any]) -> dict[str, Any]:
    leave = _pick(record, _LEAVE_FIELDS)
    duration = record.get("duration_attributes")
    if isinstance(duration, dict) and duration.get("used_units"):
        leave["used_units_by_year"] = duration["used_units"]
    leave["status"] = {True: "approved", False: "rejected"}.get(record.get("approved"), "pending")
    return leave


async def _assignees(api: _Api, employee_ids: list[str] | None) -> list[str] | None:
    if not employee_ids:
        return None
    access_ids = await _access_ids(api, employee_ids)
    return [access_ids[employee_id] for employee_id in dict.fromkeys(employee_ids)]


def _task(record: dict[str, Any]) -> dict[str, Any]:
    task = _pick(record, _TASK_FIELDS)
    if "assignee_ids" in task:
        task["assignee_access_ids"] = task.pop("assignee_ids")
    return task


def _worked(record: dict[str, Any]) -> dict[str, Any]:
    day = _pick(record, _WORKED_FIELDS)
    by_type: dict[str, int] = {}
    for block in record.get("worked_time_blocks") or []:
        by_type[block.get("time_type") or "other"] = by_type.get(block.get("time_type") or "other", 0) + (
            block.get("minutes") or 0
        )
    return {**day, "minutes_by_type": by_type} if by_type else day


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class _FactorialTool(Tool):
    """Connection fields shared by every Factorial tool."""

    integration: Annotated[str, Integration("factorial")] | None = None
    api_key: SecretStr | None = None
    token: SecretStr | None = None
    refresh_token: SecretStr | None = None
    client_id: str | None = None
    client_secret: SecretStr | None = None
    token_file: str | None = None
    environment: Literal["production", "demo"] | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {
            **super().get_config(),
            **self._annotate_config({name: getattr(self, name) for name in ("integration", *_SETTINGS)}),
        }


class _FactorialReadTool(_FactorialTool):
    """A tool that only sends GET requests."""

    read_only: bool = True


class _FactorialPersonalTool(_FactorialReadTool):
    """A reading tool that leaves sensitive personal data out unless whoever builds it asks for it."""

    include_sensitive: bool = False

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {**super().get_config(), **self._annotate_config({"include_sensitive": self.include_sensitive})}


# ---------------------------------------------------------------------------
# Company and people
# ---------------------------------------------------------------------------


class FactorialGetAccount(_FactorialReadTool):
    name: str = "factorial_get_account"
    description: str | None = (
        "Show which Factorial company this connection belongs to and, when somebody signed in, which employee they "
        "are. Also checks that the connection works."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_account() -> Any:
            api = await _Api.open(self)
            rows = _records(await api.get("api_public/credentials", "the connection"), "credentials")
            fields = ("company_id", "name", "legal_name", "employee_id", "full_name", "email", "role")
            return {"accounts": [_pick(row, fields) for row in rows], "api_version": _VERSION}

        super().__init__(handler=_get_account, **kwargs)


class FactorialListEmployees(_FactorialReadTool):
    name: str = "factorial_list_employees"
    description: str | None = (
        "Search Factorial employees by name, email, team, workplace or internal code. Returns their work details and "
        "the ids the other tools ask for. Former employees are left out by default."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_employees(
            name: _Text | None = Field(None, description="Name to look for, e.g. 'Ana Lopez'."),
            emails: list[_Text] | None = Field(None, min_length=1, max_length=100, description="Exact work emails."),
            employee_ids: _Ids | None = _employees("Only these employees."),
            team_ids: _Ids | None = Field(None, description="Members of any of these teams."),
            location_ids: _Ids | None = Field(None, description="Employees whose workplace is one of these."),
            legal_entity_ids: _Ids | None = Field(None, description="Employees hired by any of these legal entities."),
            company_identifier: _Text | None = Field(
                None, description="Code the company gives the employee, such as a badge number."
            ),
            only_managers: bool = Field(False, description="Only employees with somebody reporting to them."),
            include_terminated: bool = Field(False, description="Include former employees."),
            updated_since: _Day | None = Field(None, description="Changed on or after this day (YYYY-MM-DD)."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            filters = {
                "full_text_name": name,
                "emails[]": emails,
                "ids[]": employee_ids,
                "team_ids[]": team_ids,
                "location_ids[]": location_ids,
                "legal_entity_ids[]": legal_entity_ids,
                "company_identifier": company_identifier,
                "only_managers": only_managers,
                "only_active": not include_terminated,
                "updated_at_gteq": updated_since,
            }
            api = await _Api.open(self)
            return await _list(api, "employees/employees", _EMPLOYEE_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_employees, **kwargs)


class FactorialGetEmployee(_FactorialPersonalTool):
    name: str = "factorial_get_employee"
    description: str | None = (
        "Get the profile of a Factorial employee: work contact, managers, workplace and dates. Their job title and "
        "hours are in factorial_list_contracts."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_employee(employee_id: _Id = _identifier("employee")) -> Any:
            api = await _Api.open(self)
            employee = _record(await api.get(f"employees/employees/{employee_id}", f"employee {employee_id}"))
            return _pick(employee, _EMPLOYEE_DETAILS + (_EMPLOYEE_SENSITIVE if self.include_sensitive else ()))

        super().__init__(handler=_get_employee, **kwargs)


class FactorialCreateEmployee(_FactorialTool):
    name: str = "factorial_create_employee"
    description: str | None = (
        "Add an employee to Factorial with their first contract. Look them up by email first, since Factorial does "
        "not notice duplicates. Inviting them to use Factorial is a separate step, done in the product."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_employee(
            first_name: _Text = Field(..., description="First name."),
            last_name: _Text = Field(..., description="Last name."),
            email: _Text = Field(..., description="Work email they will sign in with."),
            starts_on: _Day = Field(..., description="First day at work (YYYY-MM-DD)."),
            ends_on: _Day | None = Field(None, description="Last day, if the contract is temporary."),
            trial_period_ends_on: _Day | None = Field(None, description="Last day of the trial period, if any."),
            job_level_uuid: _Id | None = Field(
                None, description="Job of the employee: uuid of a 'level' in factorial_list_jobs."
            ),
            manager_id: _Id | None = Field(None, description="Employee id of their manager."),
            timeoff_manager_id: _Id | None = Field(None, description="Employee id of who approves their time off."),
            team_id: _Id | None = Field(None, description="Team they join."),
            location_id: _Id | None = Field(None, description="Workplace."),
            legal_entity_id: _Id | None = Field(None, description="Legal entity that hires them."),
            company_identifier: _Text | None = Field(None, description="Code the company gives the employee."),
            phone_number: _Text | None = Field(None, description="Phone number."),
        ) -> Any:
            _ordered(starts_on, ends_on)
            _ordered(starts_on, trial_period_ends_on)
            api = await _Api.open(self)
            body = _given(
                company_id=await _company_id(api),
                first_name=first_name,
                last_name=last_name,
                email=email,
                contract_starts_on=starts_on,
                contract_effective_on=starts_on,
                ends_on=ends_on,
                has_trial_period=True if trial_period_ends_on else None,
                trial_period_ends_on=trial_period_ends_on,
                job_catalog_tree_node_uuid=job_level_uuid,
                manager_id=manager_id,
                timeoff_manager_id=timeoff_manager_id,
                team_id=team_id,
                location_id=location_id,
                legal_entity_id=legal_entity_id,
                company_identifier=company_identifier,
                phone_number=phone_number,
            )
            created = await api.write("POST", "employees/employees/create_with_contract", "the new employee", body)
            return _pick(created, _EMPLOYEE_DETAILS)

        super().__init__(handler=_create_employee, **kwargs)


class FactorialUpdateEmployee(_FactorialTool):
    name: str = "factorial_update_employee"
    description: str | None = (
        "Change the profile of a Factorial employee: name, contact details, address, managers or workplace. Only what "
        "is given changes. Bank details, national ids and contracts are changed in Factorial itself."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_employee(
            employee_id: _Id = _identifier("employee"),
            first_name: _Text | None = Field(None, description="First name."),
            last_name: _Text | None = Field(None, description="Last name."),
            preferred_name: _Text | None = Field(None, description="Name they prefer to be called."),
            pronouns: _Text | None = Field(None, description="Pronouns."),
            phone_number: _Text | None = Field(None, description="Phone number."),
            personal_email: _Text | None = Field(None, description="Personal email."),
            address_line_1: _Text | None = Field(None, description="Street address."),
            address_line_2: _Text | None = Field(None, description="Rest of the address."),
            postal_code: _Text | None = Field(None, description="Postal code."),
            city: _Text | None = Field(None, description="City."),
            state: _Text | None = Field(None, description="State, province or region."),
            country: _Text | None = Field(None, description="Two-letter country code, e.g. 'es'."),
            contact_name: _Text | None = Field(None, description="Emergency contact."),
            contact_number: _Text | None = Field(None, description="Phone number of the emergency contact."),
            company_identifier: _Text | None = Field(None, description="Code the company gives the employee."),
            manager_id: _Id | None = Field(None, description="Employee id of their manager."),
            timeoff_manager_id: _Id | None = Field(None, description="Employee id of who approves their time off."),
            location_id: _Id | None = Field(None, description="Workplace."),
            legal_entity_id: _Id | None = Field(None, description="Legal entity that employs them."),
        ) -> Any:
            if employee_id in (manager_id, timeoff_manager_id):
                raise ValueError("An employee cannot be their own manager.")
            changes = _changes(
                first_name=first_name,
                last_name=last_name,
                preferred_name=preferred_name,
                pronouns=pronouns,
                phone_number=phone_number,
                personal_email=personal_email,
                address_line_1=address_line_1,
                address_line_2=address_line_2,
                postal_code=postal_code,
                city=city,
                state=state,
                country=country,
                contact_name=contact_name,
                contact_number=contact_number,
                company_identifier=company_identifier,
                manager_id=manager_id,
                timeoff_manager_id=timeoff_manager_id,
                location_id=location_id,
                legal_entity_id=legal_entity_id,
            )
            api = await _Api.open(self)
            path, what = f"employees/employees/{employee_id}", f"employee {employee_id}"
            updated = await api.write("PUT", path, what, {"id": employee_id, **changes})
            return {**_pick(updated, _EMPLOYEE_DETAILS), "changed": sorted(changes)}

        super().__init__(handler=_update_employee, **kwargs)


class FactorialListContracts(_FactorialPersonalTool):
    name: str = "factorial_list_contracts"
    description: str | None = (
        "List the contract terms of Factorial employees: job title, hours, dates and trial period. By default the "
        "terms in force today, or the next ones for somebody who has not started. With history, every version."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_contracts(
            employee_ids: _Ids | None = _employees(),
            history: bool = Field(False, description="Every version of the terms, not only the current one."),
            effective_until: _Day | None = Field(
                None, description="With history, only versions that took effect on or before this day (YYYY-MM-DD)."
            ),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            if effective_until and not history:
                raise ValueError("effective_until only works with history=true.")
            path = "contracts/contract_versions" if history else "contracts/reference_contracts"
            fields = _CONTRACT_FIELDS + (_CONTRACT_SENSITIVE if self.include_sensitive else ())
            filters = {"employee_ids[]": employee_ids, "date": effective_until}
            return await _list(await _Api.open(self), path, fields, limit, cursor, filters)

        super().__init__(handler=_list_contracts, **kwargs)


class FactorialListTeams(_FactorialReadTool):
    name: str = "factorial_list_teams"
    description: str | None = "List Factorial teams, with the employee ids of their members and leads."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_teams(
            team_ids: _Ids | None = Field(None, description="Only these teams."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            api = await _Api.open(self)
            return await _list(api, "teams/teams", _TEAM_FIELDS, limit, cursor, {"ids[]": team_ids})

        super().__init__(handler=_list_teams, **kwargs)


class FactorialListLocations(_FactorialReadTool):
    name: str = "factorial_list_locations"
    description: str | None = "List the workplaces of the company in Factorial, with their address and time zone."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_locations(
            employee_ids: _Ids | None = _employees("Only the workplaces of these employees."),
            location_ids: _Ids | None = Field(None, description="Only these workplaces."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            filters = {"ids[]": location_ids, "employee_ids[]": employee_ids}
            api = await _Api.open(self)
            return await _list(api, "locations/locations", _LOCATION_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_locations, **kwargs)


class FactorialListLegalEntities(_FactorialReadTool):
    name: str = "factorial_list_legal_entities"
    description: str | None = "List the legal entities of the company in Factorial: the businesses that hire people."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_legal_entities(limit: int = _limit(), cursor: _Cursor | None = _cursor()) -> Any:
            api = await _Api.open(self)
            return await _list(api, "companies/legal_entities", _LEGAL_ENTITY_FIELDS, limit, cursor, {})

        super().__init__(handler=_list_legal_entities, **kwargs)


class FactorialListJobs(_FactorialReadTool):
    name: str = "factorial_list_jobs"
    description: str | None = (
        "List the job catalog of the company in Factorial: families, functions, roles and the levels of each role. A "
        "contract points to a level by its uuid. Factorial only shows the catalog to administrators."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_jobs(
            kind: Literal["family", "function", "role", "level"] = Field("role", description="What to list."),
            under: _Ids | None = Field(
                None, description="Only what is under these families, functions or roles, by uuid."
            ),
            uuids: _Ids | None = Field(
                None, description="Only these, by uuid. They must all be of the kind asked for."
            ),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            filters = {"node_type": f"jobcatalog_tree{kind}", "ancestor_uuids[]": under, "uuids[]": uuids}
            return await _list(await _Api.open(self), "job_catalog/tree_nodes", _JOB_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_jobs, **kwargs)


# ---------------------------------------------------------------------------
# Time off
# ---------------------------------------------------------------------------


class FactorialListLeaveTypes(_FactorialReadTool):
    name: str = "factorial_list_leave_types"
    description: str | None = (
        "List the types of leave in Factorial (holidays, sick leave...) with their rules. Give employee_id for the "
        "ones that employee may request."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_leave_types(
            employee_id: _Id | None = Field(None, description="Only the types this employee's policy grants."),
            on: _Day | None = Field(
                None, description="With employee_id, the day whose policy counts (YYYY-MM-DD). Today by default."
            ),
            include_inactive: bool = Field(False, description="Include types no longer in use."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            if on and not employee_id:
                raise ValueError("'on' only works with employee_id.")
            filters = {
                "active": None if include_inactive else True,
                "employee_id": employee_id,
                "reference_date": (on or date.today().isoformat()) if employee_id else None,
            }
            api = await _Api.open(self)
            return await _list(api, "timeoff/leave_types", _LEAVE_TYPE_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_leave_types, **kwargs)


class FactorialListLeaves(_FactorialReadTool):
    name: str = "factorial_list_leaves"
    description: str | None = (
        "List time off in Factorial: who is away, and the requests waiting for approval. A leave counts if any part "
        "of it falls between the two dates."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_leaves(
            start_on: _Day | None = Field(None, description="First day to look at (YYYY-MM-DD)."),
            end_on: _Day | None = Field(None, description="Last day to look at, included."),
            employee_ids: _Ids | None = _employees(),
            leave_type_ids: _Ids | None = Field(None, description="Only these types of leave."),
            status: Literal["approved", "pending", "rejected", "approved_or_pending"] | None = Field(
                None, description="Only leaves in this state. All of them by default, rejected ones included."
            ),
            leave_ids: _Ids | None = Field(None, description="Only these leaves."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            _ordered(start_on, end_on)
            filters = {
                "ids[]": leave_ids,
                "employee_ids[]": employee_ids,
                "leave_type_id[]": leave_type_ids,
                "from": start_on,
                "to": end_on,
                "approved": {"approved": True, "approved_or_pending": True, "rejected": False}.get(status or ""),
                "include_pending": True if status in ("pending", "approved_or_pending") else None,
                "include_deleted_leaves": False,
                "include_leave_type": True,
                "include_duration": True,
            }
            page = await _list(await _Api.open(self), "timeoff/leaves", (), limit, cursor, filters)
            return {**page, "items": [_leave(row) for row in page["items"]]}

        super().__init__(handler=_list_leaves, **kwargs)


class FactorialGetLeaveBalances(_FactorialReadTool):
    name: str = "factorial_get_leave_balances"
    description: str | None = (
        "Show how much time off Factorial employees have left, used and pending, for each allowance (holidays, "
        "personal days...). The unit of each allowance is days or hours."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_leave_balances(
            employee_ids: Annotated[list[_Id], Field(min_length=1, max_length=25)] = Field(
                ..., description="Employees to look up, by employee id. At most 25."
            ),
            on: _Day | None = Field(None, description="Balance on this day (YYYY-MM-DD). Today by default."),
        ) -> Any:
            api = await _Api.open(self)
            filters = {"employee_ids[]": employee_ids, "reference_date": on}
            stats = await _all(api, "timeoff/allowance_stats", "balances", filters)
            allowance_ids = sorted({str(row["allowance_id"]) for row in stats if row.get("allowance_id")})
            rows = (
                await _all(api, "timeoff/allowances", "allowances", {"ids[]": allowance_ids}) if allowance_ids else []
            )
            named = {str(row.get("id")): row for row in rows}
            items = []
            for row in stats:
                allowance = named.get(str(row.get("allowance_id")), {})
                extra = _given(allowance=allowance.get("name"), unit=allowance.get("allowance_type"))
                items.append({**_pick(row, _BALANCE_FIELDS), **extra})
            if not items and len(employee_ids) > 1:
                raise FactorialError(
                    "Factorial gave no balances. It answers nothing when one of the employees is out of reach for "
                    "this login: ask for them one at a time."
                )
            return {"items": items}

        super().__init__(handler=_get_leave_balances, **kwargs)


class FactorialListHolidays(_FactorialReadTool):
    name: str = "factorial_list_holidays"
    description: str | None = "List the public and company holidays in Factorial, which depend on the workplace."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_holidays(
            start_on: _Day | None = Field(None, description="First day (YYYY-MM-DD)."),
            end_on: _Day | None = Field(None, description="Last day, included."),
            employee_ids: _Ids | None = _employees("Only the holidays at the workplaces of these employees."),
            location_ids: _Ids | None = Field(None, description="Only the holidays at these workplaces."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            _ordered(start_on, end_on)
            filters = {
                "start_at": start_on,
                "end_at": end_on,
                "employee_ids[]": employee_ids,
                "location_ids[]": location_ids,
            }
            api = await _Api.open(self)
            return await _list(api, "holidays/company_holidays", _HOLIDAY_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_holidays, **kwargs)


def _hourly(hours: float | None, start_time: str | None, half_day: str | None) -> dict[str, Any]:
    if hours is not None and half_day is not None:
        raise ValueError("Give hours or half_day, not both.")
    return _given(
        hours_amount_in_cents=round(hours * 100) if hours is not None else None,
        start_time=start_time,
        half_day=half_day,
    )


_Clock = Annotated[str, StringConstraints(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]


class FactorialCreateLeave(_FactorialTool):
    name: str = "factorial_create_leave"
    description: str | None = (
        "Register or request time off for a Factorial employee. Whether it still needs approval depends on the type "
        "of leave: the status in the answer says so. Check factorial_list_leaves first to avoid registering it twice."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_leave(
            employee_id: _Id = Field(..., description="Employee who takes the leave."),
            leave_type_id: _Id = Field(..., description="Type of leave, from factorial_list_leave_types."),
            start_on: _Day = Field(..., description="First day off (YYYY-MM-DD)."),
            finish_on: _Day | None = Field(None, description="Last day off, included. The first day by default."),
            open_ended: bool = Field(
                False, description="No last day known yet, as in a sick leave. Only for types with allow_endless."
            ),
            half_day: _HalfDay | None = Field(None, description="Only that half of the day."),
            hours: float | None = Field(None, gt=0, le=24, description="Hours off, for a leave taken in hours."),
            start_time: _Clock | None = Field(None, description="With hours, when it starts (HH:MM)."),
            description: _Text | None = Field(None, description="Note for whoever approves it."),
        ) -> Any:
            if open_ended and finish_on:
                raise ValueError("Give finish_on or open_ended, not both.")
            if start_time and hours is None:
                raise ValueError("start_time only works with hours.")
            _ordered(start_on, finish_on)
            body = {
                "employee_id": employee_id,
                "leave_type_id": leave_type_id,
                "start_on": start_on,
                # Without this Factorial creates a leave that never ends.
                **({} if open_ended else {"finish_on": finish_on or start_on}),
                **_hourly(hours, start_time, half_day),
                **_given(description=description),
            }
            api = await _Api.open(self)
            return _leave(await api.write("POST", "timeoff/leaves", f"the leave of employee {employee_id}", body))

        super().__init__(handler=_create_leave, **kwargs)


class FactorialUpdateLeave(_FactorialTool):
    name: str = "factorial_update_leave"
    description: str | None = (
        "Change the dates, type or note of a leave in Factorial. Only what is given changes. To decide on a request, "
        "use factorial_approve_leave or factorial_reject_leave."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_leave(
            leave_id: _Id = _identifier("leave"),
            leave_type_id: _Id | None = Field(None, description="Type of leave, from factorial_list_leave_types."),
            start_on: _Day | None = Field(None, description="First day off (YYYY-MM-DD)."),
            finish_on: _Day | None = Field(None, description="Last day off, included."),
            half_day: _HalfDay | None = Field(None, description="Only that half of the day."),
            hours: float | None = Field(None, gt=0, le=24, description="Hours off, for a leave taken in hours."),
            start_time: _Clock | None = Field(None, description="With hours, when it starts (HH:MM)."),
            description: _Text | None = Field(None, description="Note for whoever approves it."),
        ) -> Any:
            _ordered(start_on, finish_on)
            changes = _changes(
                leave_type_id=leave_type_id,
                start_on=start_on,
                finish_on=finish_on,
                description=description,
                **_hourly(hours, start_time, half_day),
            )
            api, what = await _Api.open(self), f"leave {leave_id}"
            return _leave(await api.write("PUT", f"timeoff/leaves/{leave_id}", what, {"id": leave_id, **changes}))

        super().__init__(handler=_update_leave, **kwargs)


class FactorialDeleteLeave(_FactorialTool):
    name: str = "factorial_delete_leave"
    description: str | None = "Delete a leave from Factorial, whether it was approved or not. The days are given back."

    def __init__(self, **kwargs: Any) -> None:
        async def _delete_leave(leave_id: _Id = _identifier("leave")) -> Any:
            api = await _Api.open(self)
            await api.write("DELETE", f"timeoff/leaves/{leave_id}", f"leave {leave_id}")
            return {"id": leave_id, "deleted": True}

        super().__init__(handler=_delete_leave, **kwargs)


class FactorialApproveLeave(_FactorialTool):
    name: str = "factorial_approve_leave"
    description: str | None = (
        "Approve a request for time off in Factorial. If the company asks for several approvals the leave can still "
        "be pending afterwards: check the status in the answer."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _approve_leave(leave_id: _Id = _identifier("leave")) -> Any:
            api = await _Api.open(self)
            return _leave(await api.write("POST", "timeoff/leaves/approve", f"leave {leave_id}", {"id": leave_id}))

        super().__init__(handler=_approve_leave, **kwargs)


class FactorialRejectLeave(_FactorialTool):
    name: str = "factorial_reject_leave"
    description: str | None = "Reject a request for time off in Factorial."

    def __init__(self, **kwargs: Any) -> None:
        async def _reject_leave(
            leave_id: _Id = _identifier("leave"),
            reason: _Text | None = Field(None, description="Why, for the employee to read."),
        ) -> Any:
            body = {"id": leave_id, **_given(reason=reason)}
            api = await _Api.open(self)
            return _leave(await api.write("POST", "timeoff/leaves/reject", f"leave {leave_id}", body))

        super().__init__(handler=_reject_leave, **kwargs)


# ---------------------------------------------------------------------------
# Attendance
# ---------------------------------------------------------------------------


class FactorialListShifts(_FactorialReadTool):
    name: str = "factorial_list_shifts"
    description: str | None = (
        "List the time Factorial employees clocked, shift by shift, breaks included. For totals per day use "
        "factorial_list_worked_time, and for the planned roster factorial_list_planned_shifts."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_shifts(
            start_on: _Day = Field(..., description="First day (YYYY-MM-DD)."),
            end_on: _Day = Field(
                ..., description="Last day, included. Up to 31 days, or a year when employee_ids is given."
            ),
            employee_ids: _Ids | None = _employees(),
            kind: Literal["work", "breaks"] | None = Field(None, description="Only worked time, or only breaks."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            _window(start_on, end_on, employee_ids)
            filters = {
                "start_on": start_on,
                "end_on": end_on,
                "employee_ids[]": employee_ids,
                "workable": None if kind is None else kind == "work",
                "half_day": False,
                "sort_created_at_asc": True,
            }
            api = await _Api.open(self)
            return await _list(api, "attendance/shifts", _SHIFT_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_shifts, **kwargs)


class FactorialListOpenShifts(_FactorialReadTool):
    name: str = "factorial_list_open_shifts"
    description: str | None = (
        "Show who is clocked in or on a break right now in Factorial. Of clock_in only the time counts, not its date."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_open_shifts(
            employee_ids: _Ids | None = _employees(), limit: int = _limit(), cursor: _Cursor | None = _cursor()
        ) -> Any:
            api, filters = await _Api.open(self), {"employee_ids[]": employee_ids}
            return await _list(api, "attendance/open_shifts", _OPEN_SHIFT_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_open_shifts, **kwargs)


class FactorialListWorkedTime(_FactorialReadTool):
    name: str = "factorial_list_worked_time"
    description: str | None = (
        "Show the minutes each Factorial employee worked per day, split into regular and overtime. Compare them with "
        "factorial_list_expected_time."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_worked_time(
            start_on: _Day = Field(..., description="First day (YYYY-MM-DD)."),
            end_on: _Day = Field(
                ..., description="Last day, included. Up to 31 days, or a year when employee_ids is given."
            ),
            employee_ids: _Ids | None = _employees(),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            _window(start_on, end_on, employee_ids)
            filters = {
                "start_on": start_on,
                "end_on": end_on,
                "employee_ids[]": employee_ids,
                "include_time_range_category": False,
                "include_non_attendable_employees": False,
            }
            page = await _list(await _Api.open(self), "attendance/worked_times", (), limit, cursor, filters)
            return {**page, "items": [_worked(row) for row in page["items"]]}

        super().__init__(handler=_list_worked_time, **kwargs)


class FactorialListExpectedTime(_FactorialReadTool):
    name: str = "factorial_list_expected_time"
    description: str | None = (
        "Show the minutes each Factorial employee has to work per day. 'minutes' already discounts leaves and "
        "holidays, 'expected_minutes' does not."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_expected_time(
            employee_ids: _Ids = Field(..., description="Employees to look up, by employee id."),
            start_on: _Day = Field(..., description="First day (YYYY-MM-DD)."),
            end_on: _Day = Field(..., description="Last day, included. Up to a year."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            _window(start_on, end_on, employee_ids)
            filters = {"start_on": start_on, "end_on": end_on, "employee_ids[]": employee_ids}
            api = await _Api.open(self)
            return await _list(api, "attendance/estimated_times", _EXPECTED_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_expected_time, **kwargs)


class FactorialListPlannedShifts(_FactorialReadTool):
    name: str = "factorial_list_planned_shifts"
    description: str | None = (
        "List the roster in Factorial: the shifts employees are planned to work, not the time they clocked. Needs the "
        "shift management module."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_planned_shifts(
            start_on: _Day = Field(..., description="First day (YYYY-MM-DD)."),
            end_on: _Day = Field(
                ..., description="Last day, included. Up to 31 days, or a year when employee_ids is given."
            ),
            employee_ids: _Ids | None = _employees(),
            location_ids: _Ids | None = Field(None, description="Only shifts at these workplaces."),
            include_drafts: bool = Field(False, description="Include shifts employees cannot see yet."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            _window(start_on, end_on, employee_ids)
            filters = {
                "start_at": start_on,
                "end_at": end_on,
                "employee_ids[]": employee_ids,
                "location_ids[]": location_ids,
                "only_published": not include_drafts,
            }
            api = await _Api.open(self)
            return await _list(api, "shift_management/shifts", _PLANNED_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_planned_shifts, **kwargs)


class FactorialClock(_FactorialTool):
    name: str = "factorial_clock"
    description: str | None = (
        "Clock a Factorial employee in or out, or start or end their break. Check factorial_list_open_shifts first: "
        "somebody already clocked in must not be clocked in again. For a past shift use factorial_create_shift."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _clock(
            employee_id: _Id = _identifier("employee"),
            action: Literal["clock_in", "clock_out", "break_start", "break_end"] = Field(
                ..., description="What the employee does."
            ),
            at: _Moment | None = Field(
                None,
                description="When, with the UTC offset of the workplace, e.g. '2026-06-23T09:00:00+02:00'. Now by default.",
            ),
            location_type: _LocationType | None = Field(None, description="On clock_in, where they work from."),
            workplace_id: _Id | None = Field(None, description="On clock_in, the workplace, by location id."),
            break_configuration_id: _Id | None = Field(None, description="On break_start, the type of break."),
            observations: _Text | None = Field(None, description="Note for the record."),
        ) -> Any:
            if action != "clock_in" and (location_type or workplace_id):
                raise ValueError("location_type and workplace_id are only for clock_in.")
            if action != "break_start" and break_configuration_id:
                raise ValueError("break_configuration_id is only for break_start.")
            api = await _Api.open(self)
            body = _given(
                employee_id=employee_id,
                now=at or await _local_now(api, employee_id),
                location_type=location_type,
                workplace_id=workplace_id,
                time_settings_break_configuration_id=break_configuration_id,
                observations=observations,
            )
            what = f"the shift of employee {employee_id}"
            return _pick(await api.write("POST", f"attendance/shifts/{action}", what, body), _SHIFT_FIELDS)

        super().__init__(handler=_clock, **kwargs)


def _shift_times(clock_in: str | None, clock_out: str | None) -> None:
    if clock_in and clock_out:
        length = datetime.fromisoformat(clock_out) - datetime.fromisoformat(clock_in)
        if not timedelta(0) < length <= timedelta(days=1):
            raise ValueError("A shift ends after it starts, and lasts a day at most.")


class FactorialCreateShift(_FactorialTool):
    name: str = "factorial_create_shift"
    description: str | None = (
        "Add a finished shift, or a break, to the timesheet of a Factorial employee. Factorial does not notice "
        "duplicates: check factorial_list_shifts first."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_shift(
            employee_id: _Id = _identifier("employee"),
            clock_in: _Moment = Field(
                ..., description="Start, with the UTC offset of the workplace, e.g. '2026-06-23T09:00:00+02:00'."
            ),
            clock_out: _Moment = Field(..., description="End, in the same format."),
            is_break: bool = Field(False, description="Time not worked, such as a lunch break."),
            break_configuration_id: _Id | None = Field(None, description="For a break, its type."),
            location_type: _LocationType | None = Field(None, description="Where they worked from."),
            workplace_id: _Id | None = Field(None, description="Workplace, by location id."),
            observations: _Text | None = Field(None, description="Note for the record."),
        ) -> Any:
            _shift_times(clock_in, clock_out)
            if break_configuration_id and not is_break:
                raise ValueError("break_configuration_id is only for a break.")
            body = _given(
                employee_id=employee_id,
                date=clock_in[:10],
                reference_date=clock_in[:10],
                clock_in=clock_in,
                clock_out=clock_out,
                workable=not is_break,
                source="api",
                time_settings_break_configuration_id=break_configuration_id,
                location_type=location_type,
                workplace_id=workplace_id,
                observations=observations,
            )
            api, what = await _Api.open(self), f"the timesheet of employee {employee_id}"
            return _pick(await api.write("POST", "attendance/shifts", what, body), _SHIFT_FIELDS)

        super().__init__(handler=_create_shift, **kwargs)


class FactorialUpdateShift(_FactorialTool):
    name: str = "factorial_update_shift"
    description: str | None = (
        "Correct a clocked shift in Factorial: its times, place or note. Only what is given changes."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_shift(
            shift_id: _Id = _identifier("shift"),
            clock_in: _Moment | None = Field(
                None, description="Start, with the UTC offset of the workplace, e.g. '2026-06-23T09:00:00+02:00'."
            ),
            clock_out: _Moment | None = Field(None, description="End, in the same format."),
            location_type: _LocationType | None = Field(None, description="Where they worked from."),
            workplace_id: _Id | None = Field(None, description="Workplace, by location id."),
            observations: _Text | None = Field(None, description="Note for the record."),
        ) -> Any:
            _shift_times(clock_in, clock_out)
            changes = _changes(
                clock_in=clock_in,
                clock_out=clock_out,
                location_type=location_type,
                workplace_id=workplace_id,
                observations=observations,
            )
            api, path = await _Api.open(self), f"attendance/shifts/{shift_id}"
            updated = await api.write("PUT", path, f"shift {shift_id}", {"id": shift_id, **changes})
            return _pick(updated, _SHIFT_FIELDS)

        super().__init__(handler=_update_shift, **kwargs)


class FactorialDeleteShift(_FactorialTool):
    name: str = "factorial_delete_shift"
    description: str | None = "Delete a clocked shift from the timesheet of a Factorial employee. It cannot be undone."

    def __init__(self, **kwargs: Any) -> None:
        async def _delete_shift(shift_id: _Id = _identifier("shift")) -> Any:
            api = await _Api.open(self)
            await api.write("DELETE", f"attendance/shifts/{shift_id}", f"shift {shift_id}")
            return {"id": shift_id, "deleted": True}

        super().__init__(handler=_delete_shift, **kwargs)


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


class FactorialListDocuments(_FactorialReadTool):
    name: str = "factorial_list_documents"
    description: str | None = (
        "List documents in Factorial, of the company or of some employees, with their folder and signature status."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_documents(
            employee_ids: _Ids | None = _employees("Only documents of these employees, by employee id."),
            folder_id: _Id | None = Field(None, description="Only documents in this folder."),
            leave_id: _Id | None = Field(None, description="Only documents attached to this leave."),
            document_ids: _Ids | None = Field(None, description="Only these documents."),
            in_trash: bool = Field(False, description="List the trash instead."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            filters = {
                "employee_ids[]": employee_ids,
                "folder_id": folder_id,
                "leave_id": leave_id,
                "ids[]": document_ids,
                "by_trash_bin": in_trash,
                "by_pending_assignment": False,
            }
            api = await _Api.open(self)
            return await _list(api, "documents/documents", _DOCUMENT_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_documents, **kwargs)


class FactorialListDocumentFolders(_FactorialReadTool):
    name: str = "factorial_list_document_folders"
    description: str | None = "List the document folders in Factorial."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_document_folders(
            name: _Text | None = Field(None, description="Name of the folder."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            api, filters = await _Api.open(self), {"name": name, "active": True}
            return await _list(api, "documents/folders", _FOLDER_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_document_folders, **kwargs)


async def _downloaded(url: str) -> bytes:
    """The file behind a temporary link, asked for without the login. Errors never repeat the link: it opens the file."""
    import httpx

    failed = "The file could not be downloaded from Factorial's storage"
    content = bytearray()
    try:
        # Any hop has to be HTTPS too.
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
            for _ in range(4):
                if httpx.URL(url).scheme != "https":
                    raise FactorialError(f"{failed}: the link is not HTTPS.")
                async with client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = str(response.url.join(response.headers["location"]))
                        continue
                    if response.status_code != 200:
                        raise FactorialError(f"{failed} (HTTP {response.status_code}).", status=response.status_code)
                    async for chunk in response.aiter_bytes():
                        content += chunk
                        if len(content) > _MAX_FILE_BYTES:
                            raise FactorialError("The file is over 20 MB. Open it in Factorial.")
                    return bytes(content)
    except (httpx.RequestError, httpx.InvalidURL) as exc:
        raise FactorialError(f"{failed} ({type(exc).__name__}).") from None
    raise FactorialError(f"{failed}: too many redirects.")


class FactorialDownloadDocument(_FactorialTool):
    # Not read_only: it creates a link that opens the document without a login for a while.
    name: str = "factorial_download_document"
    description: str | None = "Download a document from Factorial, up to 20 MB, to read what it says."

    def __init__(self, **kwargs: Any) -> None:
        async def _download_document(document_id: _Id = _identifier("document")) -> Any:
            api, what = await _Api.open(self), f"document {document_id}"
            document = _record(await api.get(f"documents/documents/{document_id}", what))
            if (document.get("file_size") or 0) > _MAX_FILE_BYTES:
                raise ValueError("The file is over 20 MB. Open it in Factorial.")
            links = _records(
                await api.request(
                    "POST", "documents/download_urls/bulk_create", what, changes=False, json={"ids": [document_id]}
                ),
                "links",
            )
            url = next((row.get("url") for row in links if str(row.get("id")) == document_id), None)
            if not url:
                raise FactorialError(f"Factorial gave no link to {what}.")
            filename = PurePath(str(document.get("filename") or f"document-{document_id}")).name
            extension = PurePath(filename).suffix or f".{str(document.get('extension') or 'bin').lstrip('.')}"
            return File(await _downloaded(str(url)), extension=extension.lower(), name=filename)

        super().__init__(handler=_download_document, **kwargs)


class FactorialUploadDocument(_FactorialTool):
    name: str = "factorial_upload_document"
    description: str | None = (
        "Upload a file to Factorial, to an employee's documents or to the company's, and ask for signatures if "
        "needed. Whoever has to sign is notified by Factorial."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _upload_document(
            file: File = Field(..., description="File to upload, up to 20 MB."),
            filename: _Text = Field(..., description="Name to give it, with its extension, e.g. 'contract.pdf'."),
            author_employee_id: _Id = Field(..., description="Employee who uploads it."),
            space: Literal["employee", "company_public", "company_internal"] = Field(
                "employee", description="Where it goes. 'employee' needs employee_id."
            ),
            employee_id: _Id | None = Field(None, description="Employee the document is about."),
            folder_id: _Id | None = Field(None, description="Folder, from factorial_list_document_folders."),
            leave_id: _Id | None = Field(None, description="Leave it justifies, such as a sick note."),
            public: bool = Field(False, description="Mark the document as public in Factorial."),
            signee_employee_ids: _Ids | None = Field(None, description="Employees who have to sign it."),
        ) -> Any:
            if (space == "employee") != (employee_id is not None):
                raise ValueError("Give employee_id with space 'employee', and only then.")
            if not PurePath(filename).suffix or PurePath(filename).name != filename:
                raise ValueError("filename must be a name with an extension, such as 'contract.pdf', without folders.")
            content = await asyncio.to_thread(file.read)
            content = content.encode() if isinstance(content, str) else content
            if not content or len(content) > _MAX_FILE_BYTES:
                raise ValueError("The file is empty or over 20 MB.")
            api = await _Api.open(self)
            access_ids = await _access_ids(api, [author_employee_id, *(signee_employee_ids or [])])
            signees = [access_ids[signee] for signee in signee_employee_ids or []]
            form = _given(
                public=str(public).lower(),
                space="employee_my_documents" if space == "employee" else space,
                is_pending_assignment="false",
                request_esignature=str(bool(signees)).lower(),
                author_id=access_ids[author_employee_id],
                company_id=await _company_id(api),
                employee_id=employee_id,
                folder_id=folder_id,
                leave_id=leave_id,
                file_filename=filename,
            )
            # The reference requires signee_ids[], but a form has no empty list: without signees nothing is sent, as in
            # the official SDKs.
            if signees:
                form["signee_ids[]"] = signees
            kind = mimetypes.guess_type(filename)[0] or "application/octet-stream"
            what = f"document {filename!r}"
            uploaded = await api.request(
                "POST", "documents/documents", what, data=form, files={"file": (filename, content, kind)}
            )
            return _pick(_record(uploaded), _DOCUMENT_FIELDS)

        super().__init__(handler=_upload_document, **kwargs)


# ---------------------------------------------------------------------------
# Expenses
# ---------------------------------------------------------------------------


class FactorialListExpenses(_FactorialReadTool):
    name: str = "factorial_list_expenses"
    description: str | None = (
        "List the expenses of Factorial employees: receipts, mileage and per diems, with their status. Amounts are in "
        "cents: 1250 is 12.50."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_expenses(
            employee_ids: _Ids | None = _employees(),
            status: list[
                Literal[
                    "draft",
                    "pending",
                    "changes_requested",
                    "approved",
                    "rejected",
                    "reversed",
                    "in_payroll",
                    "sent_to_pay",
                    "paid",
                ]
            ]
            | None = Field(None, min_length=1, description="Only expenses in any of these states."),
            start_on: _Day | None = Field(None, description="First day of the expense (YYYY-MM-DD), with end_on."),
            end_on: _Day | None = Field(None, description="Last day of the expense, included, with start_on."),
            search: _Text | None = Field(None, description="Text to look for."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            if (start_on is None) != (end_on is None):
                raise ValueError("Give both start_on and end_on: Factorial ignores one alone.")
            _ordered(start_on, end_on)
            filters = {
                "employee_ids[]": employee_ids,
                "status[]": status,
                "from": start_on,
                "to": end_on,
                "search": search,
                "include_grouped": True,
                "include_attachments": False,
                "include_manual_drafts": status is not None and "draft" in status,
            }
            api = await _Api.open(self)
            return await _list(api, "expenses/expensables", _EXPENSE_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_expenses, **kwargs)


class FactorialGetExpense(_FactorialReadTool):
    name: str = "factorial_get_expense"
    description: str | None = (
        "Get an expense from Factorial with its detail: merchant, category and taxes, or the trip of a mileage or per "
        "diem. Amounts are in cents: 1250 is 12.50."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_expense(expense_id: _Id = Field(..., description="Id from factorial_list_expenses.")) -> Any:
            api, what = await _Api.open(self), f"expense {expense_id}"
            expense = _record(await api.get(f"expenses/expensables/{expense_id}", what))
            result = _pick(expense, _EXPENSE_FIELDS)
            for name, resource in (("expense", "expenses"), ("mileage", "mileages"), ("per_diem", "per_diems")):
                if detail_id := expense.get(f"{name}_id"):
                    detail = _record(await api.get(f"expenses/{resource}/{detail_id}", f"the detail of {what}"))
                    result["detail"] = _pick(detail, _EXPENSE_DETAILS)
                    # Only their names: the addresses open the receipts to whoever holds them.
                    files = [file.get("filename") for file in detail.get("files") or [] if isinstance(file, dict)]
                    result["files"] = [name for name in files if name]
                    break
            return result

        super().__init__(handler=_get_expense, **kwargs)


class FactorialMarkExpensesPaid(_FactorialTool):
    name: str = "factorial_mark_expenses_paid"
    description: str | None = (
        "Mark approved expenses as paid in Factorial. It moves no money: use it once they have been paid. The API has "
        "no way to undo it."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _mark_expenses_paid(
            expense_ids: _Ids = Field(..., description="Expenses to mark, by id from factorial_list_expenses."),
        ) -> Any:
            api, what = await _Api.open(self), f"expenses {', '.join(expense_ids)}"
            body = await api.request("POST", "expenses/expensables/bulk_set_to_paid", what, json={"ids": expense_ids})
            return {"items": [_pick(row, ("id", "status", "paid_at")) for row in _records(body, "expenses")]}

        super().__init__(handler=_mark_expenses_paid, **kwargs)


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


class FactorialListTasks(_FactorialReadTool):
    name: str = "factorial_list_tasks"
    description: str | None = (
        "List tasks in Factorial, by assignee, status or due date. assignee_access_ids match the access_id of "
        "factorial_list_employees."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_tasks(
            assignee_employee_id: _Id | None = Field(None, description="Only tasks assigned to this employee."),
            status: _TaskStatus | None = Field(None, description="Only tasks in this state."),
            due_on: _Day | None = Field(None, description="Only tasks due on this day (YYYY-MM-DD)."),
            task_ids: _Ids | None = Field(None, description="Only these tasks."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            api = await _Api.open(self)
            access_ids = await _access_ids(api, [assignee_employee_id]) if assignee_employee_id else {}
            filters = {
                "ids[]": task_ids,
                "assignee_id": access_ids.get(assignee_employee_id or ""),
                "task_status": status,
                "due_on": due_on,
            }
            page = await _list(api, "tasks/tasks", (), limit, cursor, filters)
            return {**page, "items": [_task(row) for row in page["items"]]}

        super().__init__(handler=_list_tasks, **kwargs)


class FactorialCreateTask(_FactorialTool):
    name: str = "factorial_create_task"
    description: str | None = "Create a task in Factorial and assign it to one or more employees."

    def __init__(self, **kwargs: Any) -> None:
        async def _create_task(
            name: _Text = Field(..., description="What has to be done, in a few words."),
            content: _Text | None = Field(None, description="Details."),
            due_on: _Day | None = Field(None, description="Due date (YYYY-MM-DD)."),
            assignee_employee_ids: _Ids | None = Field(None, description="Employees who do it, by employee id."),
            author_employee_id: _Id | None = Field(
                None,
                description="Employee who asks for it. With an API key, the first active employee of the company if "
                "left out. Ignored when somebody signed in: it is them.",
            ),
        ) -> Any:
            api = await _Api.open(self)
            body = _given(
                name=name,
                status="todo",
                content=content,
                due_on=due_on,
                assignee_ids=await _assignees(api, assignee_employee_ids),
                author_employee_id=author_employee_id,
            )
            return _task(await api.write("POST", "tasks/tasks", f"task {name!r}", body))

        super().__init__(handler=_create_task, **kwargs)


class FactorialUpdateTask(_FactorialTool):
    name: str = "factorial_update_task"
    description: str | None = (
        "Change a task in Factorial, or finish it with status 'done'. Only what is given changes, and "
        "assignee_employee_ids replaces everybody assigned before."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_task(
            task_id: _Id = _identifier("task"),
            status: _TaskStatus | None = Field(None, description="New state."),
            name: _Text | None = Field(None, description="What has to be done, in a few words."),
            content: _Text | None = Field(None, description="Details."),
            due_on: _Day | None = Field(None, description="Due date (YYYY-MM-DD)."),
            assignee_employee_ids: _Ids | None = Field(None, description="Employees who do it, by employee id."),
        ) -> Any:
            changes = _changes(
                status=status, name=name, content=content, due_on=due_on, assignee_ids=assignee_employee_ids
            )
            api = await _Api.open(self)
            if assignee_employee_ids:
                changes["assignee_ids"] = await _assignees(api, assignee_employee_ids)
            return _task(
                await api.write("PUT", f"tasks/tasks/{task_id}", f"task {task_id}", {"id": task_id, **changes})
            )

        super().__init__(handler=_update_task, **kwargs)


# ---------------------------------------------------------------------------
# Recruiting
# ---------------------------------------------------------------------------


class FactorialListJobPostings(_FactorialReadTool):
    name: str = "factorial_list_job_postings"
    description: str | None = "List the job postings of the company in Factorial, with their status and public address."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_job_postings(
            status: Literal["draft", "published", "unlisted", "archived", "cancelled"] | None = Field(
                None, description="Only postings in this state."
            ),
            team_id: _Id | None = Field(None, description="Only postings of this team."),
            location_id: _Id | None = Field(None, description="Only postings for this workplace."),
            job_posting_ids: _Ids | None = Field(None, description="Only these postings."),
            include_descriptions: bool = Field(False, description="Return the full text of each posting too."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            filters = {"ids[]": job_posting_ids, "status": status, "team_id": team_id, "location_id": location_id}
            fields = _JOB_POSTING_FIELDS + (("description",) if include_descriptions else ())
            return await _list(await _Api.open(self), "ats/job_postings", fields, limit, cursor, filters)

        super().__init__(handler=_list_job_postings, **kwargs)


class FactorialListCandidates(_FactorialReadTool):
    name: str = "factorial_list_candidates"
    description: str | None = (
        "List the people who applied for a job in Factorial, by posting or email. Where each one stands is in "
        "factorial_list_applications."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_candidates(
            job_posting_ids: _Ids | None = Field(None, description="Only candidates of these postings."),
            emails: list[_Text] | None = Field(None, min_length=1, max_length=100, description="Exact emails."),
            candidate_ids: _Ids | None = Field(None, description="Only these candidates."),
            talent_pool: bool | None = Field(
                None, description="True for those in the talent pool, False for the rest."
            ),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            filters = {
                "ids[]": candidate_ids,
                "emails[]": emails,
                "job_posting_ids[]": job_posting_ids,
                "talent_pool": talent_pool,
            }
            return await _list(await _Api.open(self), "ats/candidates", _CANDIDATE_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_candidates, **kwargs)


class FactorialListApplications(_FactorialReadTool):
    name: str = "factorial_list_applications"
    description: str | None = (
        "List applications in Factorial: which candidate applied to which posting, their phase and rating, and "
        "whether they were rejected (qualified false)."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_applications(
            job_posting_id: _Id | None = Field(None, description="Only applications to this posting."),
            phase_id: _Id | None = Field(None, description="Only applications in this phase."),
            candidate_ids: _Ids | None = Field(None, description="Only applications of these candidates."),
            qualified: bool | None = Field(
                None, description="True for those still in the running, False for rejected."
            ),
            search: _Text | None = Field(None, description="Text to look for, such as the candidate's name."),
            application_ids: _Ids | None = Field(None, description="Only these applications."),
            include_cover_letters: bool = Field(False, description="Return the cover letters too."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            filters = {
                "ids[]": application_ids,
                "ats_job_posting_id": job_posting_id,
                "ats_application_phase_id": phase_id,
                "ats_candidate_ids[]": candidate_ids,
                "qualified": qualified,
                "search": search,
            }
            fields = _APPLICATION_FIELDS + (("cover_letter",) if include_cover_letters else ())
            return await _list(await _Api.open(self), "ats/applications", fields, limit, cursor, filters)

        super().__init__(handler=_list_applications, **kwargs)


class FactorialListApplicationPhases(_FactorialReadTool):
    name: str = "factorial_list_application_phases"
    description: str | None = "List the phases candidates go through in a Factorial job posting, in order of position."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_application_phases(
            job_posting_ids: _Ids = Field(..., description="Postings to look up. Each has its own phases."),
            limit: int = _limit(),
            cursor: _Cursor | None = _cursor(),
        ) -> Any:
            api, filters = await _Api.open(self), {"ats_job_posting_ids[]": job_posting_ids}
            return await _list(api, "ats/application_phases", _PHASE_FIELDS, limit, cursor, filters)

        super().__init__(handler=_list_application_phases, **kwargs)


class FactorialListRejectionReasons(_FactorialReadTool):
    name: str = "factorial_list_rejection_reasons"
    description: str | None = "List the reasons the company uses in Factorial to reject an application."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_rejection_reasons(limit: int = _limit(), cursor: _Cursor | None = _cursor()) -> Any:
            return await _list(await _Api.open(self), "ats/rejection_reasons", _REJECTION_FIELDS, limit, cursor, {})

        super().__init__(handler=_list_rejection_reasons, **kwargs)


class FactorialCreateApplication(_FactorialTool):
    name: str = "factorial_create_application"
    description: str | None = (
        "Add a candidate to a job posting in Factorial, as if they had applied. Look them up by email first to avoid "
        "adding them twice."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_application(
            job_posting_id: _Id = Field(..., description="Posting they apply to."),
            first_name: _Text = Field(..., description="First name."),
            last_name: _Text = Field(..., description="Last name."),
            email: _Text = Field(..., description="Email of the candidate."),
            phone: _Text | None = Field(None, description="Phone number."),
            cover_letter: _Text | None = Field(None, description="Cover letter."),
            source: _Text | None = Field(None, description="Where they come from, e.g. 'linkedin'."),
            consent_to_talent_pool: bool | None = Field(
                None, description="Whether the candidate agreed to be kept for future jobs. Only if they said so."
            ),
        ) -> Any:
            body = _given(
                ats_job_posting_id=job_posting_id,
                first_name=first_name,
                last_name=last_name,
                email=email,
                phone=phone,
                cover_letter=cover_letter,
                source=source,
                consent_to_talent_pool=consent_to_talent_pool,
            )
            api = await _Api.open(self)
            created = await api.write("POST", "ats/applications/apply", f"the application to {job_posting_id}", body)
            return _pick(created, _APPLICATION_FIELDS)

        super().__init__(handler=_create_application, **kwargs)


class FactorialMoveApplication(_FactorialTool):
    name: str = "factorial_move_application"
    description: str | None = (
        "Move an application to another phase of the same posting in Factorial. The emails and automations the "
        "company set for that phase run, so the candidate may be written to."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _move_application(
            application_id: _Id = _identifier("application"),
            phase_id: _Id = Field(..., description="Phase to move it to, from factorial_list_application_phases."),
        ) -> Any:
            body = {"id": application_id, "ats_application_phase_id": phase_id}
            api, what = await _Api.open(self), f"application {application_id}"
            return _pick(await api.write("POST", "ats/applications/move_to_phase", what, body), _APPLICATION_FIELDS)

        super().__init__(handler=_move_application, **kwargs)


class FactorialSetApplicationQualified(_FactorialTool):
    name: str = "factorial_set_application_qualified"
    description: str | None = "Reject an application in Factorial, or bring a rejected one back."

    def __init__(self, **kwargs: Any) -> None:
        async def _set_application_qualified(
            application_id: _Id = _identifier("application"),
            qualified: bool = Field(..., description="False rejects it, True brings it back."),
            rejection_reason_id: _Id | None = Field(
                None, description="When rejecting, the reason, from factorial_list_rejection_reasons."
            ),
            comment: _Text | None = Field(None, description="When rejecting, why in your own words."),
        ) -> Any:
            if qualified and (rejection_reason_id or comment):
                raise ValueError("rejection_reason_id and comment are only for rejecting.")
            body = {
                "id": application_id,
                "qualified": qualified,
                **_given(ats_rejection_reason_id=rejection_reason_id, disqualified_reason=comment),
            }
            api, what = await _Api.open(self), f"application {application_id}"
            return _pick(await api.write("PUT", f"ats/applications/{application_id}", what, body), _APPLICATION_FIELDS)

        super().__init__(handler=_set_application_qualified, **kwargs)
