"""Odoo tools over its external API: contacts, CRM, sales, invoices, products, stock, purchases, projects, the messages
of a record, and generic readers and writers for every other model.

Connection, first match wins for each value:

- Tool fields ``url``, ``api_key``, ``database`` and ``username``.
- ``Integration("odoo")`` credentials with those same names.
- Env ``ODOO_URL``, ``ODOO_API_KEY``, ``ODOO_DATABASE`` and ``ODOO_USERNAME``, read only without an integration, so a
  server's settings never complete someone else's connection.

None is an argument of a tool: the key goes to the configured server only, and redirects are not followed. The key acts
as the user who created it, whose access rights are the first boundary.

Which API, by the version of the server (https://www.odoo.com/documentation/20.0/developer/reference/external_api.html):

- Odoo 19 and later: JSON-2, ``POST /json/2/<model>/<method>`` with the key as a bearer token. ``database`` is only
  needed when the server has several, and ``username`` never.
- Odoo 16, 17 and 18: JSON-RPC, ``POST /jsonrpc``, which also takes ``database`` and ``username``. Odoo removes it in
  version 22 (Online 21.1), and these versions have nothing else.

The version is asked once and remembered for a few minutes, with the user's language, time zone and companies.
``server_version`` on the tool skips the question. Fields and methods that changed between versions were compared in
the source of 16 to 20: a tool asks for the fields the server has before reading or writing them.

What the generic tools refuse, whatever the key may do (``_open_model``, ``_open_field`` and ``_path``):

- Models that hold users, groups, keys, settings, server code or other people's messages, and any path that goes
  through one (``partner_id.user_ids.login``). A record that leads to one shows its id and not its name.
- Fields that hold a secret, or that Odoo shows to administrators only.
- Writing fields that Odoo marks as read-only: a document's status changes with the tool for it.
- Methods. No tool takes one, and the only ones ever called are the literals in this file.

Dates go out and come in with the user's time zone. Odoo stores UTC.

Reading tools declare ``read_only``. The others change the database.
"""

import asyncio
import hashlib
import html
import ipaddress
import json
import os
import re
import time
from datetime import UTC, date, datetime, tzinfo
from difflib import get_close_matches
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from ..core.tool import Tool
from ..errors import CredentialNotAvailable
from ..platform.integrations import Integration
from ._address import login_address, origin

if TYPE_CHECKING:
    import httpx

_PROVIDER = "Odoo"
_CREDENTIALS = {
    "url": "ODOO_URL",
    "api_key": "ODOO_API_KEY",
    "database": "ODOO_DATABASE",
    "username": "ODOO_USERNAME",
}
_OLDEST_VERSION = 16
#: The first version with JSON-2.
_JSON2_VERSION = 19

_MAX_DETAIL = 1_000
_MAX_TEXT = 5_000
_MAX_LINES = 500
_READ_ATTEMPTS = 3
#: Longest wait before repeating a read.
_MAX_WAIT = 10.0
_SESSION_SECONDS = 600.0

#: Models the tools with a `model` argument never open, by the start of their name.
_CLOSED_MODELS = (
    "ir.",  # settings, server code, scheduled jobs, access rights, views, files
    "res.users",  # with its keys, sessions and devices
    "res.groups",
    "res.role",
    "res.config",
    "res.device",
    "res.session",
    "change.password",
    "auth",
    "oauth",
    "base.",  # modules, automations, merging contacts
    "base_import",
    "portal.",  # gives access to the portal
    "mail.",  # messages, outgoing mail and templates, which run code
    "discuss.",
    "im_livechat",
    "bus.",
    "sms.",
    "snailmail.",
    "whatsapp.",
    "mailing.",
    "marketing.",
    "fetchmail.",
    "iap",
    "payment.",
    "certificate",
    "account_edi_proxy_client",
    "calendar.provider",
    "google.",
    "microsoft.",
    "ai.",
    "mcp.",
    "web_editor.",
    "website",  # its keys, its pages and the scripts in them
    "web_tour.",  # steps the browser of the users runs
    "studio.",
    "web_studio.",
    "spreadsheet.dashboard.share",  # links that open without a login
    "privacy.",
    # Common modules of the community: stored method calls, SQL and copies of what others changed.
    "queue.",
    "sql.",
    "bi.sql.",
    "auditlog.",
)
_OPEN_MODELS = frozenset({"mail.activity", "mail.activity.type", "mail.activity.plan"})
#: Read, not written: the settings of a company, the accounts that suppliers are paid to, the permits to change closed
#: accounts and who from outside sees a project.
_UNWRITABLE_MODELS = frozenset({"res.company", "res.partner.bank", "account.lock_exception", "project.collaborator"})
#: Fields that confirm or validate a document, now or on a later date. Odoo lets some of them be written.
_STATUS_FIELDS = frozenset({"state", "auto_post"})
#: Names of fields that hold a secret, a login or code the server runs.
_PRIVATE_FIELD = re.compile(
    r"passw|pwd|secret(?!ar)|token|credential|signup|oauth|passkey|(api|private)_?key|"
    r"(^|_)(key|keys|pin|otp|totp|pass|login|python)(_|$)",
    re.IGNORECASE,
)
_ADMIN_GROUPS = frozenset({"base.group_system", "base.group_erp_manager"})

_MODEL = re.compile(r"[a-z_][a-z0-9_]*(\.[a-z0-9_]+)*")
_HOST = re.compile(r"[a-z0-9._-]+|[0-9a-f:.]+")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TAG = re.compile(r"<[^>]*>")
_BREAK = re.compile(r"<\s*(br|/p|/div|/li|/tr|/h\d)\b[^>]*>", re.IGNORECASE)
_NOT_TEXT = re.compile(r"<(style|script)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
#: A link with one of these opens the document, or the account, to whoever has it.
_LINK_TOKEN = re.compile(r"((?:access_|signup_|auth_)?(?:token|hash)=)[^&\s\"'<>]+", re.IGNORECASE)

_ANY_TO_MANY = ("one2many", "many2many")
_RELATIONS = ("many2one", *_ANY_TO_MANY)
_NUMBERS = ("integer", "float", "monetary")
_COMPARISONS = ("=", "!=", ">", ">=", "<", "<=")
_OPERATORS = (
    *_COMPARISONS,
    "in",
    "not in",
    "like",
    "not like",
    "ilike",
    "not ilike",
    "=like",
    "=ilike",
    "child_of",
    "parent_of",
)
_ARITY = {"&": 1, "|": 1, "!": 0}
_GRANULARITIES = ("day", "week", "month", "quarter", "year")
_AGGREGATES = ("sum", "avg", "min", "max", "count_distinct")
_ATTRIBUTES = (
    "type",
    "relation",
    "string",
    "required",
    "readonly",
    "selection",
    "groups",
    "states",
    "searchable",
    "sortable",
)

DomainValue = str | int | float | bool | None
OdooDomain = list[str | list[DomainValue | list[DomainValue]]]


class OdooError(ValueError):
    """Odoo refused a request, or what answered is not Odoo."""

    def __init__(self, message: str, *, status: int | None = None, name: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.name = name
        """The Python exception Odoo raised, e.g. ``odoo.exceptions.AccessError``."""


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class _Login(NamedTuple):
    url: str
    key: str
    database: str | None
    username: str | None

    def scrub(self, text: str) -> str:
        return text.replace(self.key, "[key]")


class _Session(NamedTuple):
    """What the tools need to know about the server and the user of the key."""

    version: str
    major: int
    user_id: int
    user_name: str
    language: str | None
    timezone: str | None
    company_id: int
    company_ids: tuple[int, ...]


#: Sessions by address, database, user and a digest of the key.
_SESSIONS: dict[tuple[str | None, ...], tuple[float, _Session]] = {}


def _secret(value: Any) -> str | None:
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    return (str(value).strip() or None) if value is not None else None


def _is_local(host: str) -> bool:
    """Whether `host` is this machine or one in a private network."""
    # An address can also be a single number: http://134744072 is 8.8.8.8.
    is_name = not host[0].isdigit()
    if is_name and "." not in host and ":" not in host or host.endswith((".localhost", ".local", ".lan", ".internal")):
        return True
    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return address.is_private or address.is_loopback


def _server_address(url: str) -> str:
    """``https://example.odoo.com/odoo/contacts`` -> ``https://example.odoo.com``. Odoo always lives at the root.

    The message never repeats `url`, which could carry a login.
    """
    import httpx

    expected = "Odoo url must be the address of the server, such as https://example.odoo.com"
    try:
        parsed = httpx.URL(login_address(None, url, provider=_PROVIDER) or "")
        host = parsed.raw_host.decode("ascii")
    except (httpx.InvalidURL, UnicodeDecodeError):
        raise ValueError(f"{expected}.") from None
    if parsed.scheme not in ("https", "http") or not _HOST.fullmatch(host):
        raise ValueError(f"{expected}.")
    if parsed.userinfo or parsed.query:
        raise ValueError(f"{expected}, with nothing else in it. The rest goes in api_key, database and username.")
    if not re.fullmatch(r"/?|/(web|odoo)(/.*)?", parsed.path):
        raise ValueError(f"{expected}, without a path.")
    if parsed.scheme == "http" and not _is_local(host):
        raise ValueError(
            "Odoo tools only use plain HTTP inside a private network: the key and the company's data could be read on "
            "the way. Use the https:// address of the server."
        )
    return origin(parsed)


async def _login(tool: Any) -> _Login:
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
    missing = [name for name in ("url", "api_key") if not found[name]]
    if missing:
        error = CredentialNotAvailable(
            _PROVIDER, missing=missing, env_vars=[env_vars[name] for name in missing if name in env_vars]
        )
        # That error lets the platform run the tool with a connection of its own: never when this one names a server,
        # nor when the tool is limited to a company or to some models, which that connection would not know about.
        limited = tool.company_id is not None or getattr(tool, "models", None) is not None
        raise ValueError(str(error)) if any(found.values()) or given or limited else error
    return _Login(_server_address(str(found["url"])), str(found["api_key"]), found["database"], found["username"])


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


async def _pause(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _retry_wait(response: "httpx.Response", attempt: int) -> float | None:
    """Seconds to wait before asking again, or None when asking again is pointless."""
    if response.status_code not in (429, 502, 503, 504):
        return None
    asked = response.headers.get("Retry-After", "").strip()
    wait = float(asked) if asked.isdigit() else 2.0 ** (attempt - 1)
    return wait if wait <= _MAX_WAIT else None


def _maybe_done(what: str) -> str:
    return f"It may have been done all the same ({what}): read the record before trying again."


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]}... [{len(text) - limit} more characters]"


def _major(version: Any) -> int | None:
    """``"saas~18.2+e"``, ``18`` or ``"18.0-20261215"`` -> 18."""
    match = re.match(r"(?:saas[~-])?(\d+)", str(version))
    return int(match[1]) if match else None


class _Odoo:
    """The configured server, for as long as one tool call lasts."""

    def __init__(self, tool: Any, *, company_id: int | None = None, language: str | None = None) -> None:
        if tool.company_id is not None and company_id not in (None, tool.company_id):
            raise ValueError(f"This tool only works on company {tool.company_id}, not on company {company_id}.")
        self._tool = tool
        self._company_id = tool.company_id or company_id
        self._language = language
        self._described: dict[str, dict[str, dict[str, Any]]] = {}
        self.context: dict[str, Any] = {}

    async def __aenter__(self) -> "_Odoo":
        import httpx

        self._login = await _login(self._tool)
        # The certificate check stays on: httpx's default.
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0), follow_redirects=False)
        try:
            self.session = await self._sign_in()
            await self._set_context()
        except BaseException:
            await self._client.aclose()
            raise
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self._client.aclose()

    # -- who and where ------------------------------------------------------

    @property
    def zone(self) -> tzinfo | None:
        """The user's time zone, UTC if they have none, or None if this machine does not know it."""
        name = self.session.timezone
        if not name or name == "UTC":
            return UTC
        try:
            return ZoneInfo(name)
        except (KeyError, ValueError, OSError):
            return None

    def _session_key(self) -> tuple[str | None, ...]:
        login = self._login
        digest = hashlib.sha256(login.key.encode()).hexdigest()
        return (login.url, login.database, login.username, digest, self._tool.server_version)

    async def _sign_in(self) -> _Session:
        key = self._session_key()
        until, session = _SESSIONS.get(key, (0.0, None))
        if session is not None and until > time.monotonic():
            self._json2, self._user_id = session.major >= _JSON2_VERSION, session.user_id
            return session

        version = self._tool.server_version or await self._ask_version()
        major = _major(version)
        if major is None:
            raise ValueError(f"{version!r} is not an Odoo version. Use one such as '18.0'.")
        if major < _OLDEST_VERSION:
            raise ValueError(f"The server runs Odoo {version}. These tools need version {_OLDEST_VERSION} or later.")
        self._json2 = major >= _JSON2_VERSION
        if self._json2:
            self._user_id = (await self.call("res.users", "context_get", what="signing in"))["uid"]
        else:
            self._user_id = await self._authenticate()
        fields = ["name", "lang", "tz", "company_id", "company_ids"]
        [user] = await self.call(
            "res.users", "read", [self._user_id], fields=fields, what="reading the user of the key"
        )
        session = _Session(
            version=str(version),
            major=major,
            user_id=self._user_id,
            user_name=user["name"],
            language=user["lang"] or None,
            timezone=user["tz"] or None,
            company_id=user["company_id"][0],
            company_ids=tuple(user["company_ids"]),
        )
        now = time.monotonic()
        for old in [old for old, (until, _) in _SESSIONS.items() if until <= now]:
            del _SESSIONS[old]
        _SESSIONS[key] = (now + _SESSION_SECONDS, session)
        return session

    async def _ask_version(self) -> str:
        """The version, which every server tells without a login."""
        url = self._login.url
        # The first address is the documented one, since 19. The second is what Odoo's own web client asks before.
        attempts = (("GET", "/web/version", None), ("POST", "/web/webclient/version_info", {}))
        for method, path, body in attempts:
            response = await self._send(method, path, body, what="asking for its version")
            if 300 <= response.status_code < 400:
                raise self._moved(response)
            content = _json(response)
            found = content.get("result", content) if isinstance(content, dict) else {}
            if response.status_code == 200 and isinstance(found, dict):
                version = found.get("version") or found.get("server_version")
                if version:
                    return str(version)
        raise OdooError(
            f"What answers at {url} does not say which version of Odoo it is. Check url. If it is right, the web "
            "server is keeping /web/version and /web/webclient/version_info to itself: set server_version on the tool."
        )

    async def _authenticate(self) -> int:
        login = self._login
        missing = [name for name in ("database", "username") if not getattr(login, name)]
        if missing:
            raise ValueError(
                f"Odoo {_JSON2_VERSION - 1} and earlier also need {' and '.join(missing)}: the name of the database, "
                "and the login of the user the key belongs to. On Odoo Online the database is usually the name before "
                ".odoo.com."
            )
        user_id = await self._rpc(
            "common", "authenticate", [login.database, login.username, login.key, {}], "signing in"
        )
        if not user_id:
            raise OdooError("Odoo refused the login: check username, api_key and database.", name="AccessDenied")
        return int(user_id)

    async def _set_context(self) -> None:
        session = self.session
        self.context = {"lang": self._language or session.language, "tz": session.timezone}
        if self._company_id is not None:
            if self._company_id not in session.company_ids:
                mine = ", ".join(map(str, session.company_ids))
                raise ValueError(f"The user of the key does not work in company {self._company_id}, only in: {mine}.")
            self.context["allowed_company_ids"] = [self._company_id]
        if self._language not in (None, session.language):
            # Odoo answers in English, without a word, when the language is not installed.
            found = await self.call("res.lang", "search_read", domain=[], fields=["code"], what="reading languages")
            installed = sorted(language["code"] for language in found)
            if self._language not in installed:
                raise ValueError(f"Odoo does not have the language {self._language!r}, only: {', '.join(installed)}.")

    @property
    def company_is_given(self) -> bool:
        """Whether the tool or the call already said which company to work in."""
        return self._company_id is not None

    def work_in(self, company: Any) -> None:
        """Act as in `company`, the ``company_id`` of the record: its journals, taxes and currency."""
        if self._company_id is None and company:
            company_id = company[0] if isinstance(company, list) else company
            others = [other for other in self.session.company_ids if other != company_id]
            self.context["allowed_company_ids"] = [company_id, *others]

    # -- calls --------------------------------------------------------------

    async def call(
        self,
        model: str,
        method: str,
        ids: list[int] | None = None,
        *,
        what: str,
        writes: bool = False,
        context: dict[str, Any] | None = None,
        **arguments: Any,
    ) -> Any:
        """Call a method of a model. `method` is always a literal of this file.

        A read is repeated if the connection fails. What `writes` is sent once. `what` says it in words, such as
        "confirming sales order 5".
        """
        full_context = {**self.context, **(context or {})}
        if not self._json2:
            login = self._login
            positional: list[Any] = [ids] if ids is not None else []
            if method in ("create", "write"):
                # The modules that extend these two name their argument as they like.
                positional += arguments.values()
                arguments = {}
            args = [login.database, self._user_id, login.key, model, method, positional]
            args.append({**arguments, "context": full_context})
            return await self._rpc("object", "execute_kw", args, what, writes=writes, model=model)

        body = {**arguments, "context": full_context}
        if ids is not None:
            body["ids"] = ids
        try:
            return await self._json2_call(model, method, body, what, writes)
        except OdooError as exc:
            # Same as above, for JSON-2: it answers which name it expected, before running anything.
            expected = re.search(r"missing a required argument: '(\w+)'", str(exc))
            if exc.status != 422 or not expected or method not in ("create", "write"):
                raise
            [(given, values)] = arguments.items()
            body.pop(given)
            return await self._json2_call(model, method, {**body, expected[1]: values}, what, writes)

    async def _json2_call(self, model: str, method: str, body: dict[str, Any], what: str, writes: bool) -> Any:
        response = await self._send("POST", f"/json/2/{model}/{method}", body, what=what, writes=writes, signed=True)
        content = _json(response)
        if response.status_code == 200 and content is not _NOT_JSON:
            return content
        raise self._refused(response, content if isinstance(content, dict) else {}, what, writes, model)

    async def _rpc(
        self, service: str, method: str, args: list[Any], what: str, *, writes: bool = False, model: str = ""
    ) -> Any:
        body = {
            "jsonrpc": "2.0",
            "method": "call",
            "id": 1,
            "params": {"service": service, "method": method, "args": args},
        }
        response = await self._send("POST", "/jsonrpc", body, what=what, writes=writes)
        content = _json(response)
        if response.status_code == 200 and isinstance(content, dict) and "jsonrpc" in content:
            if "error" not in content:
                return content.get("result")  # left out when a method returns nothing
            error = content["error"]
            raise self._refused(response, error.get("data") or error, what, writes, model)
        raise self._refused(response, {}, what, writes, model)

    async def _send(
        self, method: str, path: str, body: Any, *, what: str, writes: bool = False, signed: bool = False
    ) -> "httpx.Response":
        import httpx

        login = self._login
        headers = {"Accept": "application/json", "User-Agent": "timbal"}
        if signed:
            headers["Authorization"] = f"bearer {login.key}"
            if login.database:
                headers["X-Odoo-Database"] = login.database
        attempts = 1 if writes else _READ_ATTEMPTS
        for attempt in range(1, attempts + 1):
            try:
                response = await self._client.request(
                    method, f"{login.url}{path}", headers=headers, **({} if body is None else {"json": body})
                )
            except httpx.RequestError as exc:
                if attempt < attempts and isinstance(
                    exc, httpx.ReadError | httpx.WriteError | httpx.RemoteProtocolError
                ):
                    await _pause(2.0 ** (attempt - 1))
                    continue
                reason = login.scrub(f"{type(exc).__name__}: {exc}".rstrip(": "))
                sent = not isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout)
                if writes and sent:
                    message = (
                        f"The connection to {login.url} failed before Odoo answered ({reason}). {_maybe_done(what)}"
                    )
                else:
                    message = f"Could not reach Odoo at {login.url} ({reason})."
                raise OdooError(message) from None
            wait = _retry_wait(response, attempt)
            if attempt == attempts or wait is None:
                break
            await _pause(wait)
        return response

    def _moved(self, response: "httpx.Response") -> OdooError:
        import httpx

        try:
            target = origin(response.url.join(response.headers.get("location", "")))
        except (httpx.InvalidURL, UnicodeDecodeError):
            target = "another address"
        return OdooError(
            f"{self._login.url} redirects to {target}, and the key is not sent along. Set url to the address Odoo "
            "itself uses.",
            status=response.status_code,
        )

    def _refused(
        self, response: "httpx.Response", error: dict[str, Any], what: str, writes: bool, model: str
    ) -> OdooError:
        """What went wrong, in words that say how to fix it. `error` is Odoo's own account of it, or empty."""
        status, url = response.status_code, self._login.url
        name = str(error.get("name") or "")
        kind = name.rsplit(".", 1)[-1]
        # Only the message: `debug` is the traceback of the server.
        detail = _cut(" ".join(str(error.get("message") or "").split()), _MAX_DETAIL) or "it gave no reason"

        if 300 <= status < 400:
            return self._moved(response)
        if status == 429:
            wait = response.headers.get("Retry-After", "")
            when = f"in {wait} seconds" if wait.isdigit() else "later"
            message = f"Odoo is refusing requests for now because it had too many ({what}, HTTP 429). Try again {when}."
        elif not name:
            if self._json2 and status == 404:
                message = (
                    f"There is no Odoo database behind {url} for this request ({what}). If the server has several, set "
                    "database to the right one."
                )
            else:
                message = f"What answered at {url} is not Odoo's API ({what}, HTTP {status}). Check url."
            if writes:
                message = f"{message} {_maybe_done(what)}"
        elif kind in ("AccessDenied", "Unauthorized"):
            _SESSIONS.pop(self._session_key(), None)
            if self._json2:
                message = (
                    "Odoo refused the API key. It may have expired or been deleted: create another in the user's "
                    f"preferences, under security. A password does not work since Odoo {_JSON2_VERSION}."
                )
            else:
                message = "Odoo refused the login: check username, api_key and database."
        elif name.startswith("psycopg2") and "ReadOnly" in kind:
            message = f"The API key is read-only, so Odoo did not do it ({what}). It takes a key with write access."
        elif name.startswith("psycopg2.OperationalError") and what == "signing in":
            message = f"Odoo at {url} could not open the database {self._login.database!r}. Check database."
        elif kind == "AccessError":
            message = f"The user of the key may not do this ({what}): {detail}"
        elif kind == "MissingError":
            message = f"Odoo does not have that record ({what}): {detail}"
        elif (
            kind == "NotFound"
            and "the model" in detail
            or kind == "UserError"
            and what.startswith("reading the fields")
        ):
            message = (
                f"This Odoo does not have the model {model!r}. Its app may not be installed. "
                "odoo_get_server and odoo_list_models say what there is."
            )
        elif kind in ("UserError", "ValidationError", "RedirectWarning", "UnprocessableEntity"):
            message = f"Odoo refused it ({what}): {detail}"
        else:
            message = f"Odoo failed ({what}): {kind}: {detail}"
        return OdooError(self._login.scrub(message), status=status, name=name or None)

    # -- fields -------------------------------------------------------------

    async def describe(self, model: str) -> dict[str, dict[str, Any]]:
        """The fields of a model the user may see, by name."""
        if model not in self._described:
            self._described[model] = await self.call(
                model, "fields_get", attributes=list(_ATTRIBUTES), what=f"reading the fields of {model}"
            )
        return self._described[model]


_NOT_JSON = object()


def _json(response: "httpx.Response") -> Any:
    try:
        return json.loads(response.content)
    except ValueError:
        return _NOT_JSON


# ---------------------------------------------------------------------------
# What the generic tools may touch
# ---------------------------------------------------------------------------


def _is_closed(model: str) -> bool:
    return model.startswith(_CLOSED_MODELS) and model not in _OPEN_MODELS


def _open_model(tool: Any, model: str, *, write: bool = False) -> str:
    """`model` if the tools that take one may open it."""
    if not _MODEL.fullmatch(model):
        raise ValueError(f"{model!r} is not a model. They look like 'res.partner'.")
    if _is_closed(model):
        raise ValueError(
            f"These tools do not open {model!r}: models with users, access rights, settings, server code or messages "
            "are closed to them."
        )
    if write and model in _UNWRITABLE_MODELS:
        raise ValueError(f"These tools do not change {model!r}, only read it.")
    allowed = getattr(tool, "models", None)
    if allowed is not None and model not in allowed:
        raise ValueError(f"This tool only works on these models, not on {model!r}: {', '.join(allowed)}.")
    return model


def _is_private(name: str, meta: dict[str, Any]) -> bool:
    groups = {group.strip() for group in str(meta.get("groups") or "").split(",") if group.strip()}
    shown_to = {group for group in groups if not group.startswith("!")}
    return bool(_PRIVATE_FIELD.search(name)) or bool(shown_to) and shown_to <= _ADMIN_GROUPS


def _open_field(model: str, name: str, fields: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The description of a field, if the model has it and it is not private."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"{name!r} is not a field name.")
    if _PRIVATE_FIELD.search(name):
        raise ValueError(f"The field {name!r} of {model} is private, and these tools do not open it.")
    if name not in fields:
        close = get_close_matches(name, fields, n=3)
        hint = f" Close to it: {', '.join(close)}." if close else ""
        raise ValueError(f"{model} has no field {name!r} the user of the key can see.{hint}")
    if _is_private(name, fields[name]):
        raise ValueError(f"The field {name!r} of {model} is private, and these tools do not open it.")
    return fields[name]


async def _path(odoo: _Odoo, tool: Any, model: str, path: str) -> dict[str, Any]:
    """The description of the last field of ``partner_id.country_id.code``, once every step of the way is open."""
    *steps, last = path.split(".")
    for step in steps:
        meta = _searchable(model, step, await odoo.describe(model))
        if meta["type"] not in _RELATIONS:
            raise ValueError(f"{step!r} in {path!r} does not lead to another model.")
        model = _open_model(tool, meta["relation"])
    return _searchable(model, last, await odoo.describe(model))


def _searchable(model: str, name: str, fields: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The same as `_open_field`, for a condition. Until 17 Odoo takes one on a field it cannot search for true, and
    answers with every record."""
    meta = _open_field(model, name, fields)
    if not meta.get("searchable"):
        raise ValueError(f"Odoo works out {name!r} of {model} when it is read, so records cannot be searched by it.")
    return meta


def _may_open(tool: Any, model: str) -> bool:
    allowed = getattr(tool, "models", None)
    return not _is_closed(model) and (allowed is None or model in allowed)


def _may_name(tool: Any, model: str) -> bool:
    """Whether to show the name of a record of `model` that another one leads to. Those of users are open."""
    return model == "res.users" or _may_open(tool, model)


async def _domain(odoo: _Odoo, tool: Any, model: str, domain: OdooDomain | None) -> list[Any]:
    """A search domain with every path checked and its dates in UTC, or an error that says what is wrong with it."""
    checked: list[Any] = []
    pending = 0
    for term in domain or []:
        if isinstance(term, str):
            if term not in _ARITY:
                raise ValueError(f"{term!r} is not part of a domain: use '&', '|', '!' or [field, operator, value].")
            pending = max(pending, 1) + _ARITY[term]
            checked.append(term)
            continue
        if len(term) != 3 or not isinstance(term[0], str) or not isinstance(term[1], str):
            raise ValueError(f"{term!r} is not a condition: it takes [field, operator, value].")
        path, operator, value = term[0], term[1].strip().lower(), term[2]
        if operator not in _OPERATORS:
            raise ValueError(f"{term[1]!r} is not an operator these tools use: {', '.join(_OPERATORS)}.")
        checked.append(_condition(odoo, tool, path, operator, value, await _path(odoo, tool, model, path)))
        pending = max(pending - 1, 0)
    if pending:
        raise ValueError(
            "The domain is incomplete: '&' and '|' go before the two conditions they join, '!' before one."
        )
    return checked


def _condition(odoo: _Odoo, tool: Any, path: str, operator: str, value: Any, meta: dict[str, Any]) -> list[Any]:
    values = value if isinstance(value, list) else [value]
    if (operator in ("in", "not in")) is not isinstance(value, list):
        raise ValueError(f"The condition on {path!r}: 'in' and 'not in' take a list, the other operators one value.")
    kind = meta["type"]
    if kind in _RELATIONS and not _may_open(tool, meta["relation"]):
        by_id = all(item is None or isinstance(item, int) for item in values)
        if operator not in ("=", "!=", "in", "not in") or not by_id:
            raise ValueError(f"{path!r} leads to {meta['relation']}, which is closed to this tool: compare its id.")
    if kind == "datetime":
        last_second = operator in ("<=", ">")
        values = [_to_utc(item, odoo.zone, end=last_second) if isinstance(item, str) else item for item in values]
    elif kind == "date":
        values = [_day(item).isoformat() if isinstance(item, str) else item for item in values]
    values = [False if item is None else item for item in values]
    return [path, operator, values if isinstance(value, list) else values[0]]


async def _order(odoo: _Odoo, model: str, order: str | None) -> str | None:
    if order is None:
        return None
    fields = await odoo.describe(model)
    terms = []
    for term in order.split(","):
        match = re.fullmatch(r"\s*(\w+)(?:\s+(asc|desc))?\s*", term, re.IGNORECASE)
        if not match:
            raise ValueError(f"{order!r} is not an order. Use field names, such as 'date_order desc, name'.")
        if not _open_field(model, match[1], fields).get("sortable"):
            raise ValueError(
                f"Odoo works out {match[1]!r} of {model} when it is read, so records cannot be sorted by it."
            )
        terms.append(f"{match[1]} {(match[2] or 'asc').lower()}")
    if not any(term.startswith("id ") for term in terms):
        terms.append("id asc")  # equal values must keep their order between pages
    return ", ".join(terms)


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def _day(value: str) -> date:
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(f"{value!r} is not a date. Use YYYY-MM-DD.") from None


def _to_utc(value: str, zone: tzinfo | None, *, end: bool = False) -> str:
    """An ISO date and time as Odoo stores it. Without an offset it is in the user's time zone. A day alone is its
    first second, or its last one with `end`."""
    text = value.strip()
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"{value!r} is not a date and time. Use YYYY-MM-DD HH:MM:SS, with an offset or not.") from None
    if end and len(text) <= 10:
        moment = moment.replace(hour=23, minute=59, second=59)
    if moment.tzinfo is None:
        if zone is None:
            raise ValueError(
                "This machine does not know the time zone of the user of the key. Give a time with its offset, such as "
                "2026-01-31T10:00+01:00, or install the tzdata package."
            )
        moment = moment.replace(tzinfo=zone)
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")


def _from_utc(value: str, zone: tzinfo | None) -> str:
    moment = datetime.fromisoformat(value).replace(tzinfo=UTC)
    return moment.astimezone(zone or UTC).isoformat(timespec="seconds")


def _plain_text(content: str) -> str:
    """The text of an HTML field, a line for each paragraph."""
    text = html.unescape(_TAG.sub("", _BREAK.sub("\n", _NOT_TEXT.sub("", content))))
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _to_html(text: str) -> str:
    """Plain text as HTML, so that nothing in it is read as a tag."""
    paragraphs = re.split(r"\n\s*\n", text.strip())
    return "".join(f"<p>{html.escape(paragraph).replace(chr(10), '<br>')}</p>" for paragraph in paragraphs)


def _shown(value: Any, kind: str, zone: tzinfo | None) -> Any:
    """A value of a record as the tools give it. Odoo says False for every kind of nothing."""
    if kind == "boolean":
        return bool(value)
    if value is False or value is None:
        return [] if kind in _ANY_TO_MANY else None
    if kind == "many2one":
        return {"id": value[0], "name": value[1]} if isinstance(value, list) else value
    if kind == "datetime":
        return _from_utc(value, zone)
    if kind == "html":
        return _cut(_LINK_TOKEN.sub(r"\1[hidden]", _plain_text(value)), _MAX_TEXT)
    if isinstance(value, str):
        return _cut(_LINK_TOKEN.sub(r"\1[hidden]", value), _MAX_TEXT)
    return value


async def _stored(
    odoo: _Odoo, tool: Any, model: str, values: dict[str, Any], *, nested: bool = False
) -> dict[str, Any]:
    """The values of a generic write as Odoo takes them, or an error that says which one cannot be written."""
    if not values:
        raise ValueError("Nothing to write: give at least one field.")
    fields = await odoo.describe(model)
    stored: dict[str, Any] = {}
    for name, value in values.items():
        meta = _open_field(model, name, fields)
        # Until 16 a read-only field may be writable in some states.
        states = str(meta.get("states") or "")
        is_status = name in _STATUS_FIELDS and model != "project.task"
        if is_status or meta.get("readonly") and "readonly" not in states:
            raise ValueError(
                f"The field {name!r} of {model} cannot be written: Odoo sets it by itself. If it is the status of a "
                "document, there is a tool for each change."
            )
        stored[name] = await _stored_value(odoo, tool, f"{model}.{name}", meta, value, nested=nested)
    return stored


async def _stored_value(odoo: _Odoo, tool: Any, name: str, meta: dict[str, Any], value: Any, *, nested: bool) -> Any:
    kind = meta["type"]
    # A record can be given a user, and nothing else of what is closed.
    if kind in ("many2one", "many2many") and _is_closed(meta["relation"]) and meta["relation"] != "res.users":
        raise ValueError(f"These tools do not write {name}: it leads to {meta['relation']}, which is closed.")
    if kind in _ANY_TO_MANY:
        return await _stored_links(odoo, tool, name, meta, value, nested=nested)
    if value is None:
        return False
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    if kind == "boolean" and isinstance(value, bool):
        return value
    if kind in _NUMBERS and is_number:
        return value
    if kind == "many2one" and is_number:
        return value
    if kind == "selection":
        options = [option[0] for option in meta.get("selection") or []]
        if not options or value in options:
            return value
        raise ValueError(f"{value!r} is not an option of {name}. They are: {', '.join(map(str, options))}.")
    if isinstance(value, str):
        if kind == "date":
            return _day(value).isoformat()
        if kind == "datetime":
            return _to_utc(value, odoo.zone)
        if kind == "html":
            return _to_html(value)
        if kind in ("char", "text"):
            return value
    expected = {
        "boolean": "true or false",
        "many2one": f"the id of a record of {meta.get('relation')}",
        "date": "a date as YYYY-MM-DD",
        "datetime": "a date and time as YYYY-MM-DD HH:MM:SS",
        "html": "plain text",
    }
    if kind in _NUMBERS or kind in ("char", "text") or kind in expected:
        raise ValueError(f"{name} takes {expected.get(kind, 'a number' if kind in _NUMBERS else 'text')}.")
    raise ValueError(f"These tools do not write {name}: it is a field of type {kind}.")


async def _stored_links(odoo: _Odoo, tool: Any, name: str, meta: dict[str, Any], value: Any, *, nested: bool) -> Any:
    """The commands Odoo takes to change a list of records. None of them deletes one."""
    many2many = meta["type"] == "many2many"

    def ids(given: Any) -> list[int]:
        if not isinstance(given, list) or not all(isinstance(item, int) and item is not True for item in given):
            raise ValueError(f"{name} takes ids of {meta['relation']}.")
        return given

    if many2many and isinstance(value, dict) and value and not value.keys() - {"add", "remove"}:
        added = [[4, record_id, 0] for record_id in ids(value.get("add", []))]
        return added + [[3, record_id, 0] for record_id in ids(value.get("remove", []))]
    if many2many and isinstance(value, list):
        return [[6, 0, ids(value)]]
    if not many2many and isinstance(value, list) and all(isinstance(line, dict) for line in value) and not nested:
        related = _open_model(tool, meta["relation"], write=True)
        commands: list[Any] = []
        for line in value:
            line_id = line.get("id")
            if line_id is not None and (not isinstance(line_id, int) or line_id < 1):
                raise ValueError(f"The id of a line of {name} has to be a number.")
            given = {field: content for field, content in line.items() if field != "id"}
            stored = await _stored(odoo, tool, related, given, nested=True)
            commands.append([1, line_id, stored] if line_id else [0, 0, stored])
        return commands
    if many2many:
        raise ValueError(f"{name} takes a list of ids, which replaces the ones it has, or {{'add': [], 'remove': []}}.")
    raise ValueError(
        f"{name} takes a list of objects: with 'id' to change that line, without it to add one. Lines inside a line "
        "are not supported."
    )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

#: A field of a tool with a name of its own: ``"tax_ids|tax_id"`` is the first of those names the server has, shown
#: under the first one. With ``*`` its records come with their names and not only their ids.
Columns = tuple[str, ...]


class _Column(NamedTuple):
    shown_as: str
    name: str
    kind: str
    relation: str | None
    named: bool


async def _columns(odoo: _Odoo, model: str, wanted: Columns) -> list[_Column]:
    fields = await odoo.describe(model)
    columns = []
    for spec in wanted:
        names = spec.removeprefix("*").split("|")
        name = next((name for name in names if name in fields), None)
        if name is not None:
            meta = fields[name]
            columns.append(_Column(names[0], name, meta["type"], meta.get("relation"), spec.startswith("*")))
    return columns


async def _records(
    odoo: _Odoo,
    model: str,
    columns: list[_Column],
    domain: list[Any],
    *,
    what: str,
    order: str | None = None,
    limit: int | None = None,
    offset: int = 0,
    archived: bool = False,
) -> list[dict[str, Any]]:
    rows = await odoo.call(
        model,
        "search_read",
        domain=domain,
        fields=[column.name for column in columns],
        offset=offset,
        limit=limit,
        order=order,
        context={"active_test": False} if archived else None,
        what=what,
    )
    zone = odoo.zone
    records = [
        {"id": row["id"], **{column.shown_as: _shown(row[column.name], column.kind, zone) for column in columns}}
        for row in rows
    ]
    for column in columns:
        if column.named and column.kind in _ANY_TO_MANY:
            await _add_names(odoo, records, column)
    return records


async def _add_names(odoo: _Odoo, records: list[dict[str, Any]], column: _Column) -> None:
    ids = sorted({linked for record in records for linked in record[column.shown_as]})
    if not ids or column.relation is None:
        return
    try:
        rows = await odoo.call(
            column.relation,
            "search_read",
            domain=[["id", "in", ids]],
            fields=["display_name"],
            context={"active_test": False},
            what=f"reading the names of {column.relation}",
        )
    except OdooError as exc:
        if not (exc.name or "").endswith("AccessError"):
            raise
        rows = []  # who may read an order may not read its invoices: the ids are still worth giving
    names = {row["id"]: row["display_name"] for row in rows}
    for record in records:
        record[column.shown_as] = [{"id": linked, "name": names.get(linked)} for linked in record[column.shown_as]]


async def _page(
    odoo: _Odoo,
    model: str,
    columns: list[_Column],
    domain: list[Any],
    *,
    limit: int,
    offset: int,
    order: str | None = None,
    archived: bool = False,
) -> dict[str, Any]:
    """A page of a search. One more record is read to know if there are others."""
    records = await _records(
        odoo,
        model,
        columns,
        domain,
        order=order,
        limit=limit + 1,
        offset=offset,
        archived=archived,
        what=f"searching {model}",
    )
    return _paged(records, limit, offset)


def _paged(records: list[dict[str, Any]], limit: int, offset: int) -> dict[str, Any]:
    has_more = len(records) > limit
    items = records[:limit]
    return {
        "items": items,
        "count": len(items),
        "has_more": has_more,
        "next_offset": offset + limit if has_more else None,
    }


async def _one(odoo: _Odoo, model: str, wanted: Columns, record_id: int, what: str) -> dict[str, Any]:
    """A record by its id, archived or not."""
    columns = await _columns(odoo, model, wanted)
    found = await _records(
        odoo, model, columns, [["id", "=", record_id]], limit=1, archived=True, what=f"reading {what} {record_id}"
    )
    if not found:
        raise OdooError(f"Odoo does not have {what} {record_id}, or the user of the key cannot see it.")
    return found[0]


async def _to_change(odoo: _Odoo, model: str, wanted: Columns, record_id: int, what: str) -> dict[str, Any]:
    """The same as `_one`, for a record about to be changed. What follows is done in its company: Odoo keeps some
    values, such as the cost of a product, apart for each one."""
    record = await _one(odoo, model, tuple(dict.fromkeys((*wanted, "company_id"))), record_id, what)
    if isinstance(record.get("company_id"), dict):
        odoo.work_in(record["company_id"]["id"])
    return record


async def _after(odoo: _Odoo, model: str, wanted: Columns, record_id: int, what: str) -> dict[str, Any]:
    """A record once changed. The change is made: failing to read it back must not look like it was not."""
    try:
        return await _one(odoo, model, wanted, record_id, what)
    except OdooError as exc:
        return {"id": record_id, "note": f"The change was made, but the record could not be read afterwards: {exc}"}


def _all_of(*conditions: list[Any] | None) -> list[Any]:
    """The conditions that were given, together. Each is a whole domain, or one ``[field, operator, value]``."""
    domain: list[Any] = []
    for condition in conditions:
        if condition:
            domain += condition if isinstance(condition[0], list) or condition[0] in _ARITY else [condition]
    return domain


def _is(field: str, value: Any, operator: str = "=") -> list[Any] | None:
    return [field, operator, value] if value is not None else None


def _text_in(text: str | None, *fields: str) -> list[Any] | None:
    """Records with `text` in any of `fields`."""
    if text is None or not text.strip():
        return None
    return ["|"] * (len(fields) - 1) + [[field, "ilike", text.strip()] for field in fields]


def _during(odoo: _Odoo, field: str, since: str | None, until: str | None, *, time_of_day: bool) -> list[Any] | None:
    """Records whose `field` is between two dates, both included. The days are those of the user's time zone."""
    days = [_day(value) if value is not None else None for value in (since, until)]
    if days[0] and days[1] and days[0] > days[1]:
        raise ValueError(f"The dates are the wrong way round: {since} is after {until}.")
    conditions = []
    for day, operator in zip(days, (">=", "<="), strict=True):
        if day is not None:
            text = day.isoformat()
            stored = _to_utc(text, odoo.zone, end=operator == "<=") if time_of_day else text
            conditions.append([field, operator, stored])
    return conditions or None


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _first_id(result: Any) -> int:
    """The id in what a method that makes a record answers: ``5``, ``[5]`` or, before 19, ``"mail.activity(5,)"``."""
    found = re.search(r"\d+", str(result))
    if not found:
        raise OdooError("Odoo did not say which record it made. Look for it before trying again.")
    return int(found[0])


async def _create(odoo: _Odoo, model: str, values: dict[str, Any], what: str, **context: Any) -> int:
    return _first_id(
        await odoo.call(model, "create", vals_list=[values], context=context, writes=True, what=f"creating {what}")
    )


async def _write(odoo: _Odoo, model: str, record_id: int, values: dict[str, Any], what: str) -> None:
    await odoo.call(model, "write", [record_id], vals=values, writes=True, what=f"changing {what} {record_id}")


async def _named_values(odoo: _Odoo, model: str, values: dict[str, Any]) -> dict[str, Any]:
    """The values given to a tool with fields of its own. A name such as ``"tax_ids|tax_id"`` is the first the server
    has."""
    fields = await odoo.describe(model)
    stored = {}
    for spec, value in values.items():
        if value is None:
            continue
        names = spec.split("|")
        name = next((name for name in names if name in fields), None)
        if name is None:
            raise ValueError(
                f"This Odoo has no {names[0]!r} in {model}. An app may be missing, or its version is older."
            )
        kind = fields[name]["type"]
        if kind == "html":
            value = _to_html(value)
        elif kind == "datetime":
            value = _to_utc(value, odoo.zone, end=True)
        elif kind == "date":
            value = _day(value).isoformat()
        elif kind == "many2many":
            value = [[6, 0, value]]
        stored[name] = value
    return stored


def _changes(values: dict[str, Any]) -> dict[str, Any]:
    if not any(value is not None for value in values.values()):
        raise ValueError("Nothing to change: give at least one field.")
    return values


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def _limit(most: int = 100) -> Any:
    return Field(20, ge=1, le=most, description="Records to return.")


def _offset() -> Any:
    return Field(0, ge=0, description="Records to skip. Pass next_offset from the previous page.")


def _company() -> Any:
    return Field(
        None, ge=1, description="Company to work in, when the user has several. Their ids are in odoo_get_server."
    )


def _language() -> Any:
    return Field(None, description="Language of translated texts, e.g. 'es_ES'. The user's own by default.")


def _identifier(what: str) -> Any:
    return Field(..., ge=1, description=f"Id of the {what}.")


def _optional_id(what: str) -> Any:
    return Field(None, ge=1, description=what)


def _model_name() -> Any:
    return Field(..., description="Technical name of the model, e.g. 'res.partner'.")


def _domain_filter() -> Any:
    return Field(
        None,
        description="Odoo search domain: conditions [field, operator, value] that must all hold, with '|', '&' and '!' "
        "before the ones they join. A field can go through relations. E.g. [['state', '=', 'sale'], '|', "
        "['partner_id.country_id.code', '=', 'ES'], ['amount_total', '>', 1000]].",
    )


def _archived() -> Any:
    return Field(False, description="Include archived records.")


def _since(what: str) -> Any:
    return Field(None, description=f"{what} on or after this date (YYYY-MM-DD).")


def _until(what: str) -> Any:
    return Field(None, description=f"{what} on or before this date (YYYY-MM-DD).")


class OdooOrderLine(BaseModel):
    """A line of a quotation or a purchase order."""

    model_config = ConfigDict(extra="forbid")

    product_id: int = Field(ge=1, description="Id of the product, from odoo_list_products.")
    quantity: float = Field(1, gt=0)
    price_unit: float | None = Field(
        None, description="Price per unit, before taxes unless they are included in it. By default, Odoo's own."
    )
    discount: float | None = Field(None, ge=0, le=100, description="Percentage, e.g. 10.")
    description: str | None = Field(None, description="Text of the line. By default, the product's.")
    tax_ids: list[int] | None = Field(None, description="Taxes. By default, the product's.")


class OdooOrderLineChange(BaseModel):
    """New values for a line of a quotation."""

    model_config = ConfigDict(extra="forbid")

    line_id: int = Field(ge=1, description="Id of the line, from odoo_get_sales_order.")
    quantity: float | None = Field(None, ge=0)
    price_unit: float | None = None
    discount: float | None = Field(None, ge=0, le=100, description="Percentage, e.g. 10.")
    description: str | None = None


class OdooInvoiceLine(BaseModel):
    """A line of an invoice: a product, or a text with its price."""

    model_config = ConfigDict(extra="forbid")

    product_id: int | None = Field(None, ge=1, description="Id of the product, from odoo_list_products.")
    description: str | None = Field(None, description="Text of the line. By default, the product's.")
    quantity: float = Field(1, gt=0)
    price_unit: float | None = Field(None, description="Price per unit. By default, the product's.")
    discount: float | None = Field(None, ge=0, le=100, description="Percentage, e.g. 10.")
    tax_ids: list[int] | None = Field(None, description="Taxes. By default, the product's or the account's.")

    @model_validator(mode="after")
    def _has_content(self) -> "OdooInvoiceLine":
        if self.product_id is None and (not self.description or self.price_unit is None):
            raise ValueError("A line without a product needs description and price_unit.")
        return self


# ---------------------------------------------------------------------------
# Tools: the server
# ---------------------------------------------------------------------------


class _OdooTool(Tool):
    """Connection fields shared by every Odoo tool."""

    integration: Annotated[str, Integration("odoo")] | None = None
    url: str | None = None
    api_key: SecretStr | None = None
    database: str | None = None
    username: str | None = None
    server_version: str | None = None
    company_id: int | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        names = ("integration", "url", "api_key", "database", "username", "server_version", "company_id")
        return {**super().get_config(), **self._annotate_config({name: getattr(self, name) for name in names})}


class _OdooReadTool(_OdooTool):
    """A tool that only calls methods that read."""

    read_only: bool = True


class _AnyModel(_OdooTool):
    """A tool that takes the model as an argument. `models` limits it to some, the ones it reaches through a relation
    included. It never opens one that is closed."""

    models: list[str] | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {**super().get_config(), **self._annotate_config({"models": self.models})}


class OdooGetServer(_OdooReadTool):
    name: str = "odoo_get_server"
    description: str | None = (
        "Get the version of Odoo, the user the key acts as, their companies, language and time zone, the installed "
        "languages, and which of the areas these tools cover are available. Also checks that the connection works."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_server() -> Any:
            async with _Odoo(self) as odoo:
                session = odoo.session
                columns = await _columns(odoo, "res.company", ("name", "currency_id", "country_id"))
                companies = await _records(
                    odoo, "res.company", columns, [["id", "in", list(session.company_ids)]], what="reading companies"
                )
                languages = await odoo.call(
                    "res.lang", "search_read", domain=[], fields=["code", "name"], what="reading languages"
                )
                found = await odoo.call("ir.model", "get_available_models", what="listing the models")
            available = {entry["model"] for entry in found}
            areas = {
                "contacts": "res.partner",
                "crm": "crm.lead",
                "sales": "sale.order",
                "invoices": "account.move",
                "products": "product.product",
                "stock": "stock.quant",
                "purchases": "purchase.order",
                "projects": "project.project",
            }
            return {
                "version": session.version,
                "user": {"id": session.user_id, "name": session.user_name},
                "language": session.language,
                "timezone": session.timezone,
                "default_company_id": session.company_id,
                "companies": companies,
                "languages": {language["code"]: language["name"] for language in languages},
                "areas": {area: model in available for area, model in areas.items()},
            }

        super().__init__(handler=_get_server, **kwargs)


class OdooListUsers(_OdooReadTool):
    name: str = "odoo_list_users"
    description: str | None = (
        "List the ids and names of the Odoo users who can be given a customer, an opportunity, a task or an activity."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_users(
            name: str | None = Field(None, description="Text the name contains."),
            limit: int = _limit(),
            offset: int = _offset(),
        ) -> Any:
            domain = _all_of(["share", "=", False], _is("name", name, "ilike"))
            async with _Odoo(self) as odoo:
                columns = [_Column("name", "name", "char", None, False)]
                return await _page(odoo, "res.users", columns, domain, order="name, id", limit=limit, offset=offset)

        super().__init__(handler=_list_users, **kwargs)


# ---------------------------------------------------------------------------
# Tools: any model
# ---------------------------------------------------------------------------


class OdooListModels(_OdooReadTool, _AnyModel):
    name: str = "odoo_list_models"
    description: str | None = (
        "List the Odoo models the user can read, those added by other modules or by hand included. "
        "Use it to find the model for something that has no tool of its own."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_models(
            search: str | None = Field(None, description="Text in the technical name or in the title."),
            limit: int = Field(50, ge=1, le=200, description="Models to return."),
            offset: int = _offset(),
        ) -> Any:
            async with _Odoo(self) as odoo:
                found = await odoo.call("ir.model", "get_available_models", what="listing the models")
            text = (search or "").strip().lower()
            models = []
            for entry in sorted(found, key=lambda entry: entry["model"]):
                if _may_open(self, entry["model"]) and text in f"{entry['model']} {entry['display_name']}".lower():
                    models.append({"model": entry["model"], "title": entry["display_name"]})
            return _paged(models[offset : offset + limit + 1], limit, offset)

        super().__init__(handler=_list_models, **kwargs)


class OdooDescribeModel(_OdooReadTool, _AnyModel):
    name: str = "odoo_describe_model"
    description: str | None = (
        "List the fields of an Odoo model: name, title, type, the model a relation leads to, the options of a "
        "selection, and whether it is required or can be written. Read it before using a model with the generic tools."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _describe_model(
            model: str = _model_name(),
            search: str | None = Field(None, description="Text in the name or in the title of the field."),
            writable_only: bool = Field(False, description="Leave out the fields that Odoo sets by itself."),
            limit: int = Field(100, ge=1, le=300, description="Fields to return."),
            offset: int = _offset(),
        ) -> Any:
            _open_model(self, model)
            async with _Odoo(self) as odoo:
                fields = await odoo.describe(model)
            text = (search or "").strip().lower()
            shown = []
            for name, meta in sorted(fields.items()):
                writable = not meta.get("readonly") or "readonly" in str(meta.get("states") or "")
                hidden = _is_private(name, meta) or meta["type"] == "binary" or writable_only and not writable
                if hidden or text not in f"{name} {meta['string']}".lower():
                    continue
                field: dict[str, Any] = {"name": name, "title": meta["string"], "type": meta["type"]}
                if meta["type"] in _RELATIONS:
                    field["model"] = meta["relation"]
                if meta["type"] == "selection":
                    field["options"] = dict(meta.get("selection") or [])
                if meta.get("required"):
                    field["required"] = True
                if not writable:
                    field["writable"] = False
                shown.append(field)
            return _paged(shown[offset : offset + limit + 1], limit, offset)

        super().__init__(handler=_describe_model, **kwargs)


async def _asked_columns(odoo: _Odoo, tool: Any, model: str, names: list[str]) -> list[_Column]:
    fields = await odoo.describe(model)
    columns = []
    for name in dict.fromkeys(names):
        if name == "id":
            continue
        if "." in name:
            raise ValueError(f"{name!r}: read {name.split('.')[0]!r} and then that record. Paths only work in domains.")
        meta = _open_field(model, name, fields)
        if meta["type"] == "binary":
            raise ValueError(f"The field {name!r} of {model} is a file, and these tools do not return files.")
        if meta["type"] in _ANY_TO_MANY and not _may_open(tool, meta["relation"]):
            raise ValueError(f"The field {name!r} leads to {meta['relation']}, which is closed to this tool.")
        columns.append(_Column(name, name, meta["type"], meta.get("relation"), False))
    return columns


def _hide_names(tool: Any, columns: list[_Column], records: list[dict[str, Any]]) -> None:
    """Leave the id alone of what leads to a model closed to this tool. Odoo always gives the name with it."""
    for record in records:
        for column in columns:
            value = record[column.shown_as]
            if not value:
                continue
            if column.kind == "many2one" and not _may_name(tool, str(column.relation)):
                value["name"] = None
            elif column.kind in ("properties", "properties_definition"):
                # Fields that users add to a project or a team, each with a model of its own.
                for entry in value:
                    if entry.get("comodel") and not _may_name(tool, entry["comodel"]):
                        for key in ("value", "default"):
                            if entry.get(key):
                                linked = entry[key] if entry["type"] == "many2many" else [entry[key]]
                                ids = [[item[0] if isinstance(item, list) else item, None] for item in linked]
                                entry[key] = ids if entry["type"] == "many2many" else ids[0]


def _fields_to_return() -> Any:
    return Field(
        ...,
        min_length=1,
        max_length=50,
        description="Fields to return, from odoo_describe_model. The id always comes.",
    )


class OdooSearchRecords(_OdooReadTool, _AnyModel):
    name: str = "odoo_search_records"
    description: str | None = (
        "Search the records of any Odoo model with a domain, e.g. crm.stage, account.journal, account.tax, "
        "project.project, stock.picking or a custom model. Prefer the tool with a name of its own when there is one."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _search_records(
            model: str = _model_name(),
            fields: list[str] = _fields_to_return(),
            domain: OdooDomain | None = _domain_filter(),
            order: str | None = Field(None, description="E.g. 'date_order desc, name'. By default, the model's."),
            include_archived: bool = _archived(),
            limit: int = _limit(200),
            offset: int = _offset(),
            language: str | None = _language(),
            company_id: int | None = _company(),
        ) -> Any:
            _open_model(self, model)
            async with _Odoo(self, company_id=company_id, language=language) as odoo:
                columns = await _asked_columns(odoo, self, model, fields)
                page = await _page(
                    odoo,
                    model,
                    columns,
                    await _domain(odoo, self, model, domain),
                    order=await _order(odoo, model, order),
                    archived=include_archived,
                    limit=limit,
                    offset=offset,
                )
            _hide_names(self, columns, page["items"])
            return page

        super().__init__(handler=_search_records, **kwargs)


class OdooGetRecords(_OdooReadTool, _AnyModel):
    name: str = "odoo_get_records"
    description: str | None = "Get records of any Odoo model by their ids, archived ones included."

    def __init__(self, **kwargs: Any) -> None:
        async def _get_records(
            model: str = _model_name(),
            record_ids: list[int] = Field(..., min_length=1, max_length=100, description="Ids of the records."),
            fields: list[str] = _fields_to_return(),
            language: str | None = _language(),
            company_id: int | None = _company(),
        ) -> Any:
            _open_model(self, model)
            async with _Odoo(self, company_id=company_id, language=language) as odoo:
                columns = await _asked_columns(odoo, self, model, fields)
                domain = [["id", "in", record_ids]]
                records = await _records(odoo, model, columns, domain, archived=True, what=f"reading {model}")
            _hide_names(self, columns, records)
            found = {record["id"]: record for record in records}
            missing = [record_id for record_id in record_ids if record_id not in found]
            items = [found[record_id] for record_id in dict.fromkeys(record_ids) if record_id in found]
            return {"items": items, "count": len(items), **({"not_found": missing} if missing else {})}

        super().__init__(handler=_get_records, **kwargs)


class OdooSummarizeRecords(_OdooReadTool, _AnyModel):
    name: str = "odoo_summarize_records"
    description: str | None = (
        "Count the records of any Odoo model that meet a domain and, if asked, add up their figures and group them: "
        "sales by month, open opportunities by stage, unpaid invoices by customer. Without group_by it gives one "
        "total. Amounts in different currencies are added as they are: group by currency_id too, or use a field in "
        "the company's currency, such as amount_total_signed of account.move."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _summarize_records(
            model: str = _model_name(),
            domain: OdooDomain | None = _domain_filter(),
            group_by: list[str] | None = Field(
                None,
                max_length=3,
                description="Fields to group by. A date takes day, week, month, quarter or year: 'date_order:month'.",
            ),
            measures: list[str] | None = Field(
                None,
                max_length=10,
                description="Figures to work out, as 'field:sum', with sum, avg, min, max or count_distinct.",
            ),
            order: str | None = Field(
                None, description="One of the measures or groups, or 'count', and asc or desc: 'amount_total:sum desc'."
            ),
            include_archived: bool = _archived(),
            limit: int = Field(50, ge=1, le=200, description="Groups to return."),
            offset: int = Field(0, ge=0, description="Groups to skip. Pass next_offset from the previous page."),
            company_id: int | None = _company(),
        ) -> Any:
            _open_model(self, model)
            async with _Odoo(self, company_id=company_id) as odoo:
                return await _summary(
                    odoo,
                    self,
                    model,
                    domain=await _domain(odoo, self, model, domain),
                    groups=list(dict.fromkeys(group_by or [])),
                    measures=list(dict.fromkeys(measures or [])),
                    order=order,
                    archived=include_archived,
                    limit=limit,
                    offset=offset,
                )

        super().__init__(handler=_summarize_records, **kwargs)


async def _summary(
    odoo: _Odoo,
    tool: Any,
    model: str,
    *,
    domain: list[Any],
    groups: list[str],
    measures: list[str],
    order: str | None,
    archived: bool,
    limit: int,
    offset: int,
) -> dict[str, Any]:
    fields = await odoo.describe(model)
    kinds: dict[str, str] = {}
    nameless = set()
    for group in groups:
        name, _, step = group.partition(":")
        meta = _open_field(model, name, fields)
        kinds[group] = kind = meta["type"]
        if (kind in ("date", "datetime")) is not (step in _GRANULARITIES):
            raise ValueError(f"group_by {group!r}: a date takes one of {', '.join(_GRANULARITIES)}, the rest nothing.")
        if kind in ("one2many", "binary", "html", "text"):
            raise ValueError(f"Records cannot be grouped by {name!r}: it is a field of type {kind}.")
        # The same as when they are read, except for users: tasks are grouped by who has them.
        if kind in ("many2one", "many2many") and not _may_name(tool, meta["relation"]):
            if kind == "many2many":
                raise ValueError(f"The field {name!r} leads to {meta['relation']}, which is closed to this tool.")
            nameless.add(group)
    for measure in measures:
        name, _, function = measure.partition(":")
        kind = _open_field(model, name, fields)["type"]
        if function not in _AGGREGATES or function in ("sum", "avg") and kind not in _NUMBERS:
            raise ValueError(f"{measure!r} is not a measure: use a field with {', '.join(_AGGREGATES)}: 'amount:sum'.")

    json2 = odoo.session.major >= _JSON2_VERSION
    # Until 18 a measure has a name of its own in the answer and in the order, and 16 only sorts by one of those.
    aliases = {measure: measure if json2 else measure.replace(":", "__") for measure in measures}
    counter = "__count" if json2 else "record_count"
    sorting = None
    if order is not None:
        match = re.fullmatch(r"\s*([\w:]+)(?:\s+(asc|desc))?\s*", order, re.IGNORECASE)
        by = {**{group: group for group in groups}, **aliases, "count": counter}.get(match[1]) if match else None
        if match is None or by is None:
            raise ValueError(
                f"The order {order!r} has to be one of the measures or groups, or 'count', and asc or desc."
            )
        sorting = f"{by} {(match[2] or 'asc').lower()}"

    context = {"active_test": False} if archived else None
    what = f"adding up {model}"
    page = {"offset": offset, "limit": limit + 1} if groups else {}
    if json2:
        rows = await odoo.call(
            model,
            "formatted_read_group",
            domain=domain,
            groupby=groups,
            aggregates=[*measures, "__count"],
            order=sorting,
            context=context,
            what=what,
            **page,
        )
    else:
        asked = [f"{counter}:count(id)"]
        for measure, alias in aliases.items():
            name, _, function = measure.partition(":")
            asked.append(f"{alias}:{function}({name})")
        rows = await odoo.call(
            model,
            "read_group",
            domain=domain,
            fields=asked,
            groupby=groups,
            orderby=sorting or False,
            lazy=False,
            context=context,
            what=what,
            **page,
        )
    zone = odoo.zone
    records = []
    for row in rows:
        record = {group: _group_value(row, group, kinds[group], zone) for group in groups}
        for group in nameless:
            if record[group]:
                record[group]["name"] = None
        record["count"] = row[counter]
        for measure, alias in aliases.items():
            value = row.get(alias)
            record[measure] = None if value is False else value
        records.append(record)
    if not groups:
        return records[0]
    return _paged(records, limit, offset)


def _group_value(row: dict[str, Any], group: str, kind: str, zone: tzinfo | None) -> Any:
    value = row.get(group)
    if kind not in ("date", "datetime"):
        return _shown(value, "many2one" if isinstance(value, list) else kind, zone)
    if not value:
        return None
    # The first day of the group. Before 19 the value is a text in the user's language, and the day is apart.
    start = value[0] if isinstance(value, list) else row["__range"][group]["from"]
    return _from_utc(start, zone)[:10] if kind == "datetime" else start[:10]


def _values_to_write() -> Any:
    return Field(
        ...,
        description="Values by field name, from odoo_describe_model. A relation to one record takes its id, and null "
        "empties a field. A many2many takes a list of ids, which replaces the ones it has, or {'add': [1], "
        "'remove': [2]}. A one2many takes a list of objects: with 'id' to change that line, without it to add one. "
        "Dates are YYYY-MM-DD, and times in the user's time zone unless they have an offset. Texts are plain text.",
    )


class OdooCreateRecord(_AnyModel):
    name: str = "odoo_create_record"
    description: str | None = (
        "Create a record of any Odoo model that has no tool of its own. Odoo may notify the people in it: a calendar "
        "event, for example, emails its attendees."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_record(
            model: str = _model_name(),
            values: dict[str, Any] = _values_to_write(),
            language: str | None = _language(),
            company_id: int | None = _company(),
        ) -> Any:
            _open_model(self, model, write=True)
            async with _Odoo(self, company_id=company_id, language=language) as odoo:
                stored = await _stored(odoo, self, model, values)
                record_id = await _create(odoo, model, stored, f"a record of {model}")
                return await _after(odoo, model, ("display_name",), record_id, f"{model} record")

        super().__init__(handler=_create_record, **kwargs)


class OdooUpdateRecords(_AnyModel):
    name: str = "odoo_update_records"
    description: str | None = (
        "Change the same fields of one or more records of any Odoo model. The fields left out keep their value. "
        "The status of an order or an invoice changes with the tool for it."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_records(
            model: str = _model_name(),
            record_ids: list[int] = Field(..., min_length=1, max_length=100, description="Ids of the records."),
            values: dict[str, Any] = _values_to_write(),
            language: str | None = _language(),
            company_id: int | None = _company(),
        ) -> Any:
            _open_model(self, model, write=True)
            async with _Odoo(self, company_id=company_id, language=language) as odoo:
                stored = await _stored(odoo, self, model, values)
                await _all_to_change(odoo, model, record_ids)
                await odoo.call(
                    model, "write", record_ids, vals=stored, writes=True, what=f"changing {model} {record_ids}"
                )
            return {"model": model, "updated": record_ids, "fields": list(values)}

        super().__init__(handler=_update_records, **kwargs)


async def _check_exist(odoo: _Odoo, model: str, record_ids: list[int]) -> list[dict[str, Any]]:
    """The company of each record. Refuses ids that are not there: Odoo does not always say so."""
    columns = [_Column("name", "display_name", "char", None, False)]
    columns += [column for column in await _columns(odoo, model, ("company_id",)) if column.relation == "res.company"]
    rows = await _records(odoo, model, columns, [["id", "in", record_ids]], archived=True, what=f"reading {model}")
    missing = sorted(set(record_ids) - {row["id"] for row in rows})
    if missing:
        raise OdooError(f"Nothing was changed. {model} has no record {', '.join(map(str, missing))} the user can see.")
    return rows


async def _all_to_change(odoo: _Odoo, model: str, record_ids: list[int]) -> None:
    """The same as `_to_change`, for several records."""
    rows = await _check_exist(odoo, model, record_ids)
    of = {row["id"]: row["company_id"]["id"] if row.get("company_id") else None for row in rows}
    if any(of.values()) and not odoo.company_is_given:
        # Those of no company are changed as in the user's own.
        companies = {company or odoo.session.company_id for company in of.values()}
        if len(companies) > 1:
            several = ", ".join(map(str, sorted(companies)))
            raise ValueError(
                f"Nothing was changed. These records belong to different companies ({several}) and Odoo keeps some "
                "values apart for each: change those of one company at a time."
            )
        odoo.work_in(companies.pop())


class OdooArchiveRecords(_AnyModel):
    name: str = "odoo_archive_records"
    description: str | None = (
        "Archive records of any Odoo model, which hides them without deleting anything, or bring archived ones back. "
        "These tools do not delete."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _archive_records(
            model: str = _model_name(),
            record_ids: list[int] = Field(..., min_length=1, max_length=100, description="Ids of the records."),
            restore: bool = Field(False, description="Bring them back instead of archiving them."),
        ) -> Any:
            _open_model(self, model, write=True)
            async with _Odoo(self) as odoo:
                fields = await odoo.describe(model)
                if not {"active", "x_active"} & fields.keys():
                    raise ValueError(f"The records of {model} cannot be archived.")
                await _all_to_change(odoo, model, record_ids)
                what = f"{'restoring' if restore else 'archiving'} {model} {record_ids}"
                if restore:
                    await odoo.call(model, "action_unarchive", record_ids, writes=True, what=what)
                else:
                    await odoo.call(model, "action_archive", record_ids, writes=True, what=what)
            return {"model": model, "restored" if restore else "archived": record_ids}

        super().__init__(handler=_archive_records, **kwargs)


# ---------------------------------------------------------------------------
# Tools: contacts
# ---------------------------------------------------------------------------

_CONTACT: Columns = (
    "name",
    "is_company",
    "parent_id",
    "function",
    "email",
    "phone",
    "mobile",
    "website",
    "street",
    "street2",
    "zip",
    "city",
    "state_id",
    "country_id",
    "vat",
    "ref",
    "lang",
    "user_id",
    "*category_id",
    "active",
)


#: Odoo copies the tax id between a company and its people, in either direction depending on the version.
_SHARED_VAT = "The people of a company share its tax id in Odoo: give vat for the company, not for one of them."


def _bare_vat(vat: str) -> str:
    """A tax id without its country, which Odoo may have or not."""
    code = re.sub(r"[\s.-]", "", vat)
    return code[2:] if code[:2].isalpha() and len(code) > 4 else code


#: The tax id of a person in Spain. Since 20 Odoo takes for a company every contact with a tax id.
_PERSONAL_ID = re.compile(r"(ES)?(\d{8}|[KLMXYZ]\d{7})[A-Z]")


def _without_personal_ids(contacts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The tax id of a person is their identity document."""
    for contact in contacts:
        vat = contact.get("vat")
        if vat and (not contact.get("is_company") or _PERSONAL_ID.fullmatch(re.sub(r"[\s.-]", "", vat).upper())):
            contact["vat"] = "hidden: it is the id of a person, ask with include_personal_tax_ids"
    return contacts


class OdooListContacts(_OdooReadTool):
    name: str = "odoo_list_contacts"
    description: str | None = (
        "Search the customers, suppliers and other contacts of Odoo, companies and people, by text, tax id or role."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_contacts(
            search: str | None = Field(None, description="Text in the name, email, phone or reference."),
            vat: str | None = Field(None, description="Tax id, e.g. 'ESB12345674'. With or without the country."),
            role: Literal["customer", "supplier"] | None = Field(
                None, description="Only those who have been invoiced, or have sent a bill."
            ),
            companies_only: bool = Field(False, description="Leave out the people."),
            company_contact_id: int | None = _optional_id("Only the people and addresses of this company."),
            user_id: int | None = _optional_id("Only those of this salesperson, from odoo_list_users."),
            include_personal_tax_ids: bool = Field(False, description="Return also the tax id of people."),
            include_archived: bool = _archived(),
            limit: int = _limit(),
            offset: int = _offset(),
            company_id: int | None = _company(),
        ) -> Any:
            rank = {"customer": "customer_rank", "supplier": "supplier_rank"}
            domain = _all_of(
                _is("vat", _bare_vat(vat) if vat else None, "ilike"),
                [rank[role], ">", 0] if role else None,
                ["is_company", "=", True] if companies_only else None,
                _is("parent_id", company_contact_id),
                _is("user_id", user_id),
            )
            async with _Odoo(self, company_id=company_id) as odoo:
                fields = await odoo.describe("res.partner")
                # The name with its company in front, which 16 has as display_name. That one is not searchable in 17.
                full_name = "complete_name" if "complete_name" in fields else "display_name"
                page = await _page(
                    odoo,
                    "res.partner",
                    await _columns(odoo, "res.partner", _CONTACT),
                    _all_of(_text_in(search, full_name, "email", "phone", "ref"), domain),
                    archived=include_archived,
                    limit=limit,
                    offset=offset,
                )
            if not include_personal_tax_ids:
                _without_personal_ids(page["items"])
            return page

        super().__init__(handler=_list_contacts, **kwargs)


def _contact_values(given: dict[str, Any]) -> dict[str, Any]:
    names = {"company_contact_id": "parent_id", "job_title": "function", "notes": "comment", "tag_ids": "category_id"}
    # Odoo joined the two phones in version 19.
    names["mobile"] = "mobile|phone" if given.get("phone") is None else "mobile"
    return {names.get(name, name): value for name, value in given.items()}


async def _place(odoo: _Odoo, country: str | None, state: str | None) -> dict[str, int | None]:
    """The ids of a country and of one of its provinces."""
    if country is None:
        if state is not None:
            raise ValueError("Give country_code along with state.")
        return {}
    code = country.strip().upper()
    found = await odoo.call(
        "res.country", "search_read", domain=[["code", "=", code]], fields=["name"], what="reading countries"
    )
    if not found:
        raise ValueError(f"{country!r} is not the code of a country. Use two letters, such as 'ES'.")
    place: dict[str, int | None] = {"country_id": found[0]["id"]}
    if state is not None:
        states = await odoo.call(
            "res.country.state",
            "search_read",
            domain=[["country_id", "=", found[0]["id"]], "|", ["code", "=ilike", state], ["name", "ilike", state]],
            fields=["name", "code"],
            what="reading provinces",
        )
        exact = [entry for entry in states if state.strip().lower() in (entry["name"].lower(), entry["code"].lower())]
        matches = exact or states
        if len(matches) != 1:
            options = ", ".join(entry["name"] for entry in matches) or "none"
            raise ValueError(f"{state!r} is not one province or state of {found[0]['name']}. Close to it: {options}.")
        place["state_id"] = matches[0]["id"]
    return place


class OdooCreateContact(_OdooTool):
    name: str = "odoo_create_contact"
    description: str | None = (
        "Create a customer, a supplier or a person in Odoo. Search first with odoo_list_contacts: Odoo accepts "
        "duplicates, and the answer lists the contacts that already had the same tax id or email."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_contact(
            name: str = Field(..., min_length=1, description="Name of the company or the person."),
            is_company: bool = Field(..., description="True for a company, False for a person."),
            company_contact_id: int | None = _optional_id("Company the person works for."),
            job_title: str | None = Field(None, description="Job position of a person."),
            vat: str | None = Field(None, description="Tax id with its country, e.g. 'ESB12345674'."),
            email: str | None = Field(None),
            phone: str | None = Field(None),
            mobile: str | None = Field(None),
            website: str | None = Field(None),
            street: str | None = Field(None),
            street2: str | None = Field(None),
            zip: str | None = Field(None, description="Postcode."),
            city: str | None = Field(None),
            country_code: str | None = Field(None, description="Two letters, e.g. 'ES'."),
            state: str | None = Field(None, description="Province or state, by name or code. Needs country_code."),
            ref: str | None = Field(None, description="Your own reference for the contact."),
            lang: str | None = Field(None, description="Language of their documents and emails, e.g. 'es_ES'."),
            user_id: int | None = _optional_id("Salesperson, from odoo_list_users."),
            tag_ids: list[int] | None = Field(None, description="Tags, from res.partner.category."),
            notes: str | None = Field(None, description="Internal notes."),
            company_id: int | None = _optional_id("Company the contact is only for. By default, all of them see it."),
        ) -> Any:
            given = _contact_values(
                {
                    "name": name,
                    "is_company": is_company,
                    "company_contact_id": company_contact_id,
                    "job_title": job_title,
                    "vat": vat,
                    "email": email,
                    "phone": phone,
                    "mobile": mobile,
                    "website": website,
                    "street": street,
                    "street2": street2,
                    "zip": zip,
                    "city": city,
                    "ref": ref,
                    "lang": lang,
                    "user_id": user_id,
                    "tag_ids": tag_ids,
                    "notes": notes,
                }
            )
            if vat is not None and company_contact_id is not None and not is_company:
                raise ValueError(_SHARED_VAT)
            async with _Odoo(self, company_id=company_id) as odoo:
                given |= await _place(odoo, country_code, state)
                given["company_id"] = self.company_id or company_id
                values = await _named_values(odoo, "res.partner", given)
                similar = await _similar_contacts(odoo, vat, email)
                contact_id = await _create(odoo, "res.partner", values, f"the contact {name!r}")
                contact = await _after(odoo, "res.partner", _CONTACT, contact_id, "contact")
            return {**contact, **({"already_there": similar} if similar else {})}

        super().__init__(handler=_create_contact, **kwargs)


async def _similar_contacts(odoo: _Odoo, vat: str | None, email: str | None) -> list[dict[str, Any]]:
    conditions = [["vat", "ilike", _bare_vat(vat)]] if vat else []
    conditions += [["email", "=ilike", email.strip()]] if email else []
    if not conditions:
        return []
    columns = await _columns(odoo, "res.partner", ("display_name", "email"))
    domain = ["|"] * (len(conditions) - 1) + conditions
    return await _records(odoo, "res.partner", columns, domain, limit=5, archived=True, what="looking for duplicates")


class OdooUpdateContact(_OdooTool):
    name: str = "odoo_update_contact"
    description: str | None = "Change the details of an Odoo contact. The fields left out keep their value."

    def __init__(self, **kwargs: Any) -> None:
        async def _update_contact(
            contact_id: int = _identifier("contact"),
            name: str | None = Field(None, min_length=1),
            company_contact_id: int | None = _optional_id("Company the person works for."),
            job_title: str | None = Field(None, description="Job position of a person."),
            vat: str | None = Field(None, description="Tax id with its country, e.g. 'ESB12345674'."),
            email: str | None = Field(None),
            phone: str | None = Field(None),
            mobile: str | None = Field(None),
            website: str | None = Field(None),
            street: str | None = Field(None),
            street2: str | None = Field(None),
            zip: str | None = Field(None, description="Postcode."),
            city: str | None = Field(None),
            country_code: str | None = Field(None, description="Two letters, e.g. 'ES'."),
            state: str | None = Field(None, description="Province or state, by name or code. Needs country_code."),
            ref: str | None = Field(None, description="Your own reference for the contact."),
            lang: str | None = Field(None, description="Language of their documents and emails, e.g. 'es_ES'."),
            user_id: int | None = _optional_id("Salesperson, from odoo_list_users."),
            tag_ids: list[int] | None = Field(None, description="Tags, instead of the ones it has."),
            notes: str | None = Field(None, description="Internal notes, instead of the ones it has."),
        ) -> Any:
            given = _contact_values(
                {
                    "name": name,
                    "company_contact_id": company_contact_id,
                    "job_title": job_title,
                    "vat": vat,
                    "email": email,
                    "phone": phone,
                    "mobile": mobile,
                    "website": website,
                    "street": street,
                    "street2": street2,
                    "zip": zip,
                    "city": city,
                    "ref": ref,
                    "lang": lang,
                    "user_id": user_id,
                    "tag_ids": tag_ids,
                    "notes": notes,
                }
            )
            _changes({**given, "country": country_code, "state": state})
            async with _Odoo(self) as odoo:
                given |= await _place(odoo, country_code, state)
                values = await _named_values(odoo, "res.partner", given)
                contact = await _to_change(odoo, "res.partner", ("is_company", "parent_id"), contact_id, "contact")
                has_company = contact["parent_id"] or company_contact_id is not None
                if vat is not None and has_company and not contact["is_company"]:
                    raise ValueError(_SHARED_VAT)
                await _write(odoo, "res.partner", contact_id, values, "contact")
                return _without_personal_ids([await _after(odoo, "res.partner", _CONTACT, contact_id, "contact")])[0]

        super().__init__(handler=_update_contact, **kwargs)


# ---------------------------------------------------------------------------
# Tools: CRM
# ---------------------------------------------------------------------------

_OPPORTUNITY: Columns = (
    "name",
    "type",
    "stage_id",
    "probability",
    "expected_revenue",
    "partner_id",
    "partner_name",
    "contact_name",
    "email_from",
    "phone",
    "mobile",
    "user_id",
    "team_id",
    "priority",
    "date_deadline",
    "*tag_ids",
    "won_status",
    "lost_reason_id",
    "active",
    "create_date",
    "date_closed",
    "company_id",
)


class OdooListOpportunities(_OdooReadTool):
    name: str = "odoo_list_opportunities"
    description: str | None = (
        "Search the opportunities and leads of Odoo CRM, by customer, stage, salesperson, date or outcome. "
        "Those open by default. A lead is a contact not qualified yet."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_opportunities(
            search: str | None = Field(None, description="Text in the title, the customer, the contact or the email."),
            status: Literal["open", "won", "lost", "all"] = Field("open"),
            kind: Literal["opportunity", "lead"] | None = Field(None, description="Both by default."),
            partner_id: int | None = _optional_id("Customer. Those of the people in a company are included."),
            stage_id: int | None = _optional_id("Stage, from the model crm.stage."),
            user_id: int | None = _optional_id("Salesperson, from odoo_list_users."),
            created_from: str | None = _since("Created"),
            created_to: str | None = _until("Created"),
            closing_from: str | None = _since("Expected to close"),
            closing_to: str | None = _until("Expected to close"),
            limit: int = _limit(),
            offset: int = _offset(),
            company_id: int | None = _company(),
        ) -> Any:
            # A lost one is archived with no probability. Archiving alone does not make it lost.
            outcome: dict[str, list[Any] | None] = {
                "open": [["active", "=", True], "|", ["stage_id", "=", False], ["stage_id.is_won", "=", False]],
                "won": [["active", "=", True], ["stage_id.is_won", "=", True]],
                "lost": [["active", "=", False], ["probability", "=", 0]],
                "all": None,
            }
            async with _Odoo(self, company_id=company_id) as odoo:
                domain = _all_of(
                    outcome[status],
                    _text_in(search, "name", "partner_name", "contact_name", "email_from", "partner_id"),
                    _is("type", kind),
                    _is("partner_id", partner_id, "child_of"),
                    _is("stage_id", stage_id),
                    _is("user_id", user_id),
                    _during(odoo, "create_date", created_from, created_to, time_of_day=True),
                    _during(odoo, "date_deadline", closing_from, closing_to, time_of_day=False),
                )
                columns = await _columns(odoo, "crm.lead", _OPPORTUNITY)
                return await _page(odoo, "crm.lead", columns, domain, archived=True, limit=limit, offset=offset)

        super().__init__(handler=_list_opportunities, **kwargs)


def _opportunity_values(given: dict[str, Any]) -> dict[str, Any]:
    names = {"email": "email_from", "company_name": "partner_name", "closing_date": "date_deadline"}
    names["notes"] = "description"
    return {names.get(name, name): value for name, value in given.items()}


def _priority(most: int) -> Any:
    return Field(None, ge=0, le=most, description=f"Stars, from 0 to {most}.")


class OdooCreateOpportunity(_OdooTool):
    name: str = "odoo_create_opportunity"
    description: str | None = (
        "Create an opportunity in Odoo CRM, or a lead if it is not qualified yet. Odoo may email the salesperson it is "
        "assigned to."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_opportunity(
            name: str = Field(..., min_length=1, description="Title, e.g. 'Website for Acme'."),
            kind: Literal["opportunity", "lead"] = Field("opportunity"),
            partner_id: int | None = _optional_id("Customer, from odoo_list_contacts."),
            company_name: str | None = Field(None, description="Company, if it is not a contact yet."),
            contact_name: str | None = Field(None, description="Person, if they are not a contact yet."),
            email: str | None = Field(None),
            phone: str | None = Field(None),
            expected_revenue: float | None = Field(None, ge=0, description="In the company's currency."),
            closing_date: str | None = Field(None, description="Expected closing date (YYYY-MM-DD)."),
            stage_id: int | None = _optional_id("Stage, from the model crm.stage. The first one by default."),
            user_id: int | None = _optional_id("Salesperson, from odoo_list_users. The user of the key by default."),
            team_id: int | None = _optional_id("Sales team, from the model crm.team."),
            tag_ids: list[int] | None = Field(None, description="Tags, from the model crm.tag."),
            priority: int | None = _priority(3),
            notes: str | None = Field(None, description="What is known about it."),
            company_id: int | None = _company(),
        ) -> Any:
            given = {
                "name": name,
                "type": kind,
                "partner_id": partner_id,
                "company_name": company_name,
                "contact_name": contact_name,
                "email": email,
                "phone": phone,
                "expected_revenue": expected_revenue,
                "closing_date": closing_date,
                "stage_id": stage_id,
                "user_id": user_id,
                "team_id": team_id,
                "tag_ids": tag_ids,
                "priority": str(priority) if priority is not None else None,
                "notes": notes,
            }
            async with _Odoo(self, company_id=company_id) as odoo:
                values = await _named_values(odoo, "crm.lead", _opportunity_values(given))
                lead_id = await _create(odoo, "crm.lead", values, f"the {kind} {name!r}")
                return await _after(odoo, "crm.lead", _OPPORTUNITY, lead_id, kind)

        super().__init__(handler=_create_opportunity, **kwargs)


class OdooUpdateOpportunity(_OdooTool):
    name: str = "odoo_update_opportunity"
    description: str | None = (
        "Change an opportunity or lead of Odoo CRM, or move it to another stage. The fields left out keep their "
        "value. To win it or lose it use odoo_close_opportunity."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_opportunity(
            opportunity_id: int = _identifier("opportunity or lead"),
            name: str | None = Field(None, min_length=1, description="Title."),
            stage_id: int | None = _optional_id("Stage, from the model crm.stage."),
            make_opportunity: bool = Field(False, description="Turn a lead into an opportunity."),
            partner_id: int | None = _optional_id("Customer, from odoo_list_contacts."),
            company_name: str | None = Field(None),
            contact_name: str | None = Field(None),
            email: str | None = Field(None),
            phone: str | None = Field(None),
            expected_revenue: float | None = Field(None, ge=0, description="In the company's currency."),
            probability: float | None = Field(None, ge=0, le=99, description="Percentage. Odoo works it out if left."),
            closing_date: str | None = Field(None, description="Expected closing date (YYYY-MM-DD)."),
            user_id: int | None = _optional_id("Salesperson, from odoo_list_users."),
            team_id: int | None = _optional_id("Sales team, from the model crm.team."),
            tag_ids: list[int] | None = Field(None, description="Tags, instead of the ones it has."),
            priority: int | None = _priority(3),
            notes: str | None = Field(None, description="Notes, instead of the ones it has."),
        ) -> Any:
            given = {
                "name": name,
                "stage_id": stage_id,
                "type": "opportunity" if make_opportunity else None,
                "partner_id": partner_id,
                "company_name": company_name,
                "contact_name": contact_name,
                "email": email,
                "phone": phone,
                "expected_revenue": expected_revenue,
                "probability": probability,
                "closing_date": closing_date,
                "user_id": user_id,
                "team_id": team_id,
                "tag_ids": tag_ids,
                "priority": str(priority) if priority is not None else None,
                "notes": notes,
            }
            _changes(given)
            async with _Odoo(self) as odoo:
                values = await _named_values(odoo, "crm.lead", _opportunity_values(given))
                lead = await _to_change(odoo, "crm.lead", ("type",), opportunity_id, "opportunity")
                if make_opportunity and lead["type"] == "lead":
                    # What the button does: it also sets the stage and the date.
                    values.pop("type")
                    await odoo.call(
                        "crm.lead",
                        "convert_opportunity",
                        [opportunity_id],
                        partner=False,
                        writes=True,
                        what=f"turning lead {opportunity_id} into an opportunity",
                    )
                    if values:
                        try:
                            await _write(odoo, "crm.lead", opportunity_id, values, "opportunity")
                        except OdooError as exc:
                            message = f"The lead is an opportunity now, but nothing else of it was changed. {exc}"
                            raise OdooError(message, status=exc.status, name=exc.name) from None
                else:
                    await _write(odoo, "crm.lead", opportunity_id, values, "opportunity")
                return await _after(odoo, "crm.lead", _OPPORTUNITY, opportunity_id, "opportunity")

        super().__init__(handler=_update_opportunity, **kwargs)


class OdooCloseOpportunity(_OdooTool):
    name: str = "odoo_close_opportunity"
    description: str | None = (
        "Mark an opportunity of Odoo CRM as won or as lost, with the reason. Losing one archives it. "
        "'reopen' brings a lost one back."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _close_opportunity(
            opportunity_id: int = _identifier("opportunity"),
            outcome: Literal["won", "lost", "reopen"] = Field(...),
            lost_reason_id: int | None = _optional_id("Why it was lost, from the model crm.lost.reason."),
        ) -> Any:
            if lost_reason_id is not None and outcome != "lost":
                raise ValueError("lost_reason_id only goes with outcome 'lost'.")
            async with _Odoo(self) as odoo:
                await _to_change(odoo, "crm.lead", ("name",), opportunity_id, "opportunity")
                ids = [opportunity_id]
                if outcome == "won":
                    what = f"winning opportunity {opportunity_id}"
                    await odoo.call("crm.lead", "action_set_won", ids, writes=True, what=what)
                elif outcome == "lost":
                    reason = {"lost_reason_id": lost_reason_id} if lost_reason_id is not None else {}
                    what = f"losing opportunity {opportunity_id}"
                    await odoo.call("crm.lead", "action_set_lost", ids, writes=True, what=what, **reason)
                else:
                    what = f"reopening opportunity {opportunity_id}"
                    await odoo.call("crm.lead", "action_unarchive", ids, writes=True, what=what)
                return await _after(odoo, "crm.lead", _OPPORTUNITY, opportunity_id, "opportunity")

        super().__init__(handler=_close_opportunity, **kwargs)


# ---------------------------------------------------------------------------
# Tools: sales
# ---------------------------------------------------------------------------

_SALES_ORDER: Columns = (
    "name",
    "state",
    "partner_id",
    "date_order",
    "validity_date",
    "commitment_date",
    "client_order_ref",
    "currency_id",
    "amount_untaxed",
    "amount_tax",
    "amount_total",
    "invoice_status",
    "delivery_status",
    "locked",
    "user_id",
    "team_id",
    "opportunity_id",
    "company_id",
)
_SALES_ORDER_DETAIL: Columns = (
    *_SALES_ORDER,
    "partner_invoice_id",
    "partner_shipping_id",
    "payment_term_id",
    "pricelist_id",
    "note",
    "*invoice_ids",
)
_SALES_LINE: Columns = (
    "product_id",
    "name",
    "display_type",
    "product_uom_qty",
    "product_uom_id|product_uom",
    "price_unit",
    "discount",
    "*tax_ids|tax_id",
    "price_subtotal",
    "price_total",
    "qty_delivered",
    "qty_invoiced",
)


async def _with_lines(
    odoo: _Odoo, model: str, wanted: Columns, record_id: int, what: str, line_model: str, parent: str, line: Columns
) -> dict[str, Any]:
    document = await _one(odoo, model, wanted, record_id, what)
    columns = await _columns(odoo, line_model, line)
    lines = await _records(
        odoo,
        line_model,
        columns,
        [[parent, "=", record_id]],
        order="sequence, id",
        limit=_MAX_LINES + 1,
        what=f"reading the lines of {what} {record_id}",
    )
    document["lines"] = lines[:_MAX_LINES]
    if len(lines) > _MAX_LINES:
        document["more_lines"] = True
    return document


async def _sales_order(odoo: _Odoo, order_id: int) -> dict[str, Any]:
    return await _with_lines(
        odoo, "sale.order", _SALES_ORDER_DETAIL, order_id, "sales order", "sale.order.line", "order_id", _SALES_LINE
    )


async def _done(odoo: _Odoo, reader: Any, record_id: int) -> dict[str, Any]:
    """The same as `_after`, for a document with its lines."""
    try:
        return await reader(odoo, record_id)
    except OdooError as exc:
        return {"id": record_id, "note": f"The change was made, but the record could not be read afterwards: {exc}"}


async def _line_values(odoo: _Odoo, model: str, line: Any) -> dict[str, Any]:
    quantity = {"sale.order.line": "product_uom_qty", "purchase.order.line": "product_qty"}.get(model, "quantity")
    return await _named_values(
        odoo,
        model,
        {
            "product_id": getattr(line, "product_id", None),
            quantity: line.quantity,
            "price_unit": line.price_unit,
            "discount": line.discount,
            "name": line.description,
            "tax_ids|tax_id|taxes_id": getattr(line, "tax_ids", None),
        },
    )


class OdooListSalesOrders(_OdooReadTool):
    name: str = "odoo_list_sales_orders"
    description: str | None = (
        "Search the quotations and sales orders of Odoo, newest first, by customer, status, date or salesperson. "
        "They come without their lines."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_sales_orders(
            search: str | None = Field(None, description="Text in the number, the customer or their reference."),
            status: Literal["quotation", "confirmed", "cancelled"] | None = Field(
                None, description="A quotation may be a draft or already sent."
            ),
            to_invoice: bool = Field(False, description="Only confirmed orders with something left to invoice."),
            partner_id: int | None = _optional_id("Customer. Those of the people in a company are included."),
            user_id: int | None = _optional_id("Salesperson, from odoo_list_users."),
            date_from: str | None = _since("Dated"),
            date_to: str | None = _until("Dated"),
            limit: int = _limit(),
            offset: int = _offset(),
            company_id: int | None = _company(),
        ) -> Any:
            # 'done' is a locked order, until version 16.
            states = {"quotation": ["draft", "sent"], "confirmed": ["sale", "done"], "cancelled": ["cancel"]}
            async with _Odoo(self, company_id=company_id) as odoo:
                domain = _all_of(
                    _text_in(search, "name", "client_order_ref", "partner_id"),
                    ["state", "in", states[status]] if status else None,
                    ["invoice_status", "=", "to invoice"] if to_invoice else None,
                    _is("partner_id", partner_id, "child_of"),
                    _is("user_id", user_id),
                    _during(odoo, "date_order", date_from, date_to, time_of_day=True),
                )
                columns = await _columns(odoo, "sale.order", _SALES_ORDER)
                order = "date_order desc, id desc"
                return await _page(odoo, "sale.order", columns, domain, order=order, limit=limit, offset=offset)

        super().__init__(handler=_list_sales_orders, **kwargs)


class OdooGetSalesOrder(_OdooReadTool):
    name: str = "odoo_get_sales_order"
    description: str | None = (
        "Get an Odoo quotation or sales order with its lines, what has been delivered and invoiced, and its invoices."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_sales_order(order_id: int = _identifier("quotation or order")) -> Any:
            async with _Odoo(self) as odoo:
                return await _sales_order(odoo, order_id)

        super().__init__(handler=_get_sales_order, **kwargs)


class OdooCreateQuotation(_OdooTool):
    name: str = "odoo_create_quotation"
    description: str | None = (
        "Create a draft quotation in Odoo. Prices, taxes and terms are the customer's unless given. Nothing is sent "
        "and nothing is confirmed: odoo_send_quotation and odoo_confirm_sales_order do that."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_quotation(
            partner_id: int = _identifier("customer, from odoo_list_contacts"),
            lines: list[OdooOrderLine] = Field(..., min_length=1, max_length=100),
            validity_date: str | None = Field(None, description="Last day to accept it (YYYY-MM-DD)."),
            client_order_ref: str | None = Field(None, description="The customer's own reference."),
            opportunity_id: int | None = _optional_id("Opportunity it comes from."),
            user_id: int | None = _optional_id("Salesperson, from odoo_list_users."),
            payment_term_id: int | None = _optional_id("Payment terms, from the model account.payment.term."),
            note: str | None = Field(None, description="Terms and conditions printed on it."),
            company_id: int | None = _company(),
        ) -> Any:
            async with _Odoo(self, company_id=company_id) as odoo:
                values = await _named_values(
                    odoo,
                    "sale.order",
                    {
                        "partner_id": partner_id,
                        "validity_date": validity_date,
                        "client_order_ref": client_order_ref,
                        "opportunity_id": opportunity_id,
                        "user_id": user_id,
                        "payment_term_id": payment_term_id,
                        "note": note,
                    },
                )
                values["order_line"] = [[0, 0, await _line_values(odoo, "sale.order.line", line)] for line in lines]
                order_id = await _create(odoo, "sale.order", values, "the quotation")
                return await _done(odoo, _sales_order, order_id)

        super().__init__(handler=_create_quotation, **kwargs)


class OdooUpdateQuotation(_OdooTool):
    name: str = "odoo_update_quotation"
    description: str | None = (
        "Change an Odoo quotation that is not confirmed yet: add, change or remove lines, or its details. "
        "What is left out stays as it is."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_quotation(
            order_id: int = _identifier("quotation"),
            add_lines: list[OdooOrderLine] | None = Field(None, max_length=100),
            change_lines: list[OdooOrderLineChange] | None = Field(None, max_length=100),
            remove_line_ids: list[int] | None = Field(None, description="Lines to delete from the quotation."),
            validity_date: str | None = Field(None, description="Last day to accept it (YYYY-MM-DD)."),
            client_order_ref: str | None = Field(None, description="The customer's own reference."),
            user_id: int | None = _optional_id("Salesperson, from odoo_list_users."),
            payment_term_id: int | None = _optional_id("Payment terms, from the model account.payment.term."),
            note: str | None = Field(None, description="Terms and conditions, instead of the ones it has."),
        ) -> Any:
            details = {
                "validity_date": validity_date,
                "client_order_ref": client_order_ref,
                "user_id": user_id,
                "payment_term_id": payment_term_id,
                "note": note,
            }
            _changes({**details, "lines": add_lines or change_lines or remove_line_ids or None})
            async with _Odoo(self) as odoo:
                order = await _to_change(odoo, "sale.order", _SALES_ORDER, order_id, "sales order")
                if order["state"] not in ("draft", "sent"):
                    raise ValueError(f"{order['name']} is not a quotation any more: its status is {order['state']!r}.")
                touched = [line.line_id for line in change_lines or []] + (remove_line_ids or [])
                unknown = sorted(set(touched) - await _lines_of(odoo, order_id, touched))
                if unknown or len(set(touched)) < len(touched):
                    problem = f"has no line {', '.join(map(str, unknown))}" if unknown else "has a line given twice"
                    raise ValueError(f"{order['name']} {problem}. The ids are in odoo_get_sales_order.")
                values = await _named_values(odoo, "sale.order", details)
                commands: list[Any] = []
                for change in change_lines or []:
                    changed = await _line_values(odoo, "sale.order.line", change)
                    if not changed:
                        raise ValueError(f"Nothing to change in line {change.line_id}.")
                    commands.append([1, change.line_id, changed])
                commands += [[2, line_id, 0] for line_id in remove_line_ids or []]
                commands += [[0, 0, await _line_values(odoo, "sale.order.line", line)] for line in add_lines or []]
                if commands:
                    values["order_line"] = commands
                await _write(odoo, "sale.order", order_id, values, "quotation")
                return await _done(odoo, _sales_order, order_id)

        super().__init__(handler=_update_quotation, **kwargs)


async def _lines_of(odoo: _Odoo, order_id: int, line_ids: list[int]) -> set[int]:
    """Which of these lines are in a sales order."""
    if not line_ids:
        return set()
    columns = await _columns(odoo, "sale.order.line", ("order_id",))
    domain = [["order_id", "=", order_id], ["id", "in", line_ids]]
    lines = await _records(
        odoo, "sale.order.line", columns, domain, what=f"reading the lines of sales order {order_id}"
    )
    return {line["id"] for line in lines}


async def _email_of(odoo: _Odoo, partner: dict[str, Any] | None) -> str:
    """The email of who gets a document. Without one Odoo would mark it as sent all the same."""
    if partner is None:
        raise ValueError("The document has no customer to send it to.")
    contact = await _one(odoo, "res.partner", ("email",), partner["id"], "contact")
    if not contact["email"]:
        raise ValueError(f"{partner['name']} has no email. Add it with odoo_update_contact first.")
    return contact["email"]


class OdooSendQuotation(_OdooTool):
    name: str = "odoo_send_quotation"
    description: str | None = (
        "Email an Odoo quotation, or a confirmed order, to its customer: the PDF, with the company's own template. "
        "The email leaves at once and cannot be taken back."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _send_quotation(order_id: int = _identifier("quotation or order")) -> Any:
            async with _Odoo(self) as odoo:
                order = await _one(odoo, "sale.order", _SALES_ORDER, order_id, "sales order")
                if order["state"] == "cancel":
                    raise ValueError(f"{order['name']} is cancelled.")
                email = await _email_of(odoo, order["partner_id"])
                odoo.work_in(order["company_id"] and order["company_id"]["id"])
                await _email_order(odoo, order_id, order["name"])
                sent = await _after(odoo, "sale.order", _SALES_ORDER, order_id, "sales order")
            return {**sent, "sent_to": email}

        super().__init__(handler=_send_quotation, **kwargs)


async def _email_form(
    odoo: _Odoo,
    model: str,
    button: Literal["action_quotation_send", "action_invoice_sent", "action_send_and_print"],
    record_id: int,
    name: str,
) -> dict[str, Any]:
    """The context of the form a button to email a document opens, which has the template of the email."""
    # Otherwise an administrator is first asked for the layout of the documents, if nobody has chosen it.
    context = {"discard_logo_check": True}
    opened = await odoo.call(model, button, [record_id], context=context, what=f"preparing the email of {name}")
    form = opened.get("context") if isinstance(opened, dict) else None
    if not form or not (form.get("default_template_id") or form.get("default_mail_template_id")):
        raise OdooError(f"Odoo has no email template for {name}, so nothing was sent.")
    return form


async def _post_template(odoo: _Odoo, model: str, record_id: int, form: dict[str, Any], name: str) -> None:
    """Email a document with the template of its form, in version 16."""
    await odoo.call(
        model,
        "message_post_with_template",
        [record_id],
        template_id=form["default_template_id"],
        email_layout_xmlid=form.get("default_email_layout_xmlid"),
        context={"mark_so_as_sent": True, "mark_invoice_as_sent": True, "force_email": True},
        writes=True,
        what=f"sending {name}",
    )


async def _email_order(odoo: _Odoo, order_id: int, name: str) -> None:
    form = await _email_form(odoo, "sale.order", "action_quotation_send", order_id, name)
    if odoo.session.major < 17:
        await _post_template(odoo, "sale.order", order_id, form, name)
        return
    # The form copies the template into itself when it is created with this context.
    composer = await _create(odoo, "mail.compose.message", {}, f"the email of {name}", **form)
    what = f"sending {name}"
    await odoo.call("mail.compose.message", "action_send_mail", [composer], context=form, writes=True, what=what)


class OdooConfirmSalesOrder(_OdooTool):
    name: str = "odoo_confirm_sales_order"
    description: str | None = (
        "Confirm an Odoo quotation, which makes it a sales order. Depending on what is sold, Odoo then reserves stock "
        "and creates deliveries, purchase orders or projects. It sends no email to the customer by itself."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _confirm_sales_order(order_id: int = _identifier("quotation")) -> Any:
            async with _Odoo(self) as odoo:
                order = await _one(odoo, "sale.order", _SALES_ORDER, order_id, "sales order")
                if order["state"] not in ("draft", "sent"):
                    raise ValueError(f"{order['name']} is not a quotation: its status is {order['state']!r}.")
                odoo.work_in(order["company_id"] and order["company_id"]["id"])
                what = f"confirming {order['name']}"
                await odoo.call("sale.order", "action_confirm", [order_id], writes=True, what=what)
                return await _done(odoo, _sales_order, order_id)

        super().__init__(handler=_confirm_sales_order, **kwargs)


class OdooCancelSalesOrder(_OdooTool):
    name: str = "odoo_cancel_sales_order"
    description: str | None = (
        "Cancel an Odoo quotation or sales order, with its pending deliveries and draft invoices. The customer is not "
        "told. An order with a validated invoice needs a credit note too."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _cancel_sales_order(order_id: int = _identifier("quotation or order")) -> Any:
            async with _Odoo(self) as odoo:
                order = await _one(odoo, "sale.order", _SALES_ORDER, order_id, "sales order")
                if order["state"] == "cancel":
                    raise ValueError(f"{order['name']} is already cancelled.")
                odoo.work_in(order["company_id"] and order["company_id"]["id"])
                # Until 18 Odoo answers with a form to email the customer, and cancels nothing, unless told this.
                context = {"disable_cancel_warning": True}
                what = f"cancelling {order['name']}"
                await odoo.call("sale.order", "action_cancel", [order_id], context=context, writes=True, what=what)
                cancelled = await _after(odoo, "sale.order", _SALES_ORDER, order_id, "sales order")
            if cancelled.get("state", "cancel") != "cancel":
                raise OdooError(f"Odoo did not cancel {order['name']}: its status is {cancelled['state']!r}.")
            return cancelled

        super().__init__(handler=_cancel_sales_order, **kwargs)


class OdooInvoiceSalesOrder(_OdooTool):
    name: str = "odoo_invoice_sales_order"
    description: str | None = (
        "Create the draft invoice of an Odoo sales order, with what is left to invoice: what was ordered or what was "
        "delivered, as each product says. odoo_post_invoice validates it afterwards."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _invoice_sales_order(order_id: int = _identifier("sales order")) -> Any:
            async with _Odoo(self) as odoo:
                order = await _one(odoo, "sale.order", _SALES_ORDER_DETAIL, order_id, "sales order")
                if order["state"] not in ("sale", "done"):
                    raise ValueError(f"{order['name']} is not confirmed: its status is {order['state']!r}.")
                if order["invoice_status"] != "to invoice":
                    raise ValueError(
                        f"{order['name']} has nothing to invoice now: its invoice status is "
                        f"{order['invoice_status']!r}. Some products are only invoiced once delivered."
                    )
                odoo.work_in(order["company_id"] and order["company_id"]["id"])
                active = {"active_model": "sale.order", "active_ids": [order_id], "active_id": order_id}
                form = {"advance_payment_method": "delivered"}
                wizard = await _create(
                    odoo, "sale.advance.payment.inv", form, f"the invoice of {order['name']}", **active
                )
                what = f"invoicing {order['name']}"
                await odoo.call(
                    "sale.advance.payment.inv", "create_invoices", [wizard], context=active, writes=True, what=what
                )
                before = {invoice["id"] for invoice in order.get("invoice_ids", [])}
                after = await _after(odoo, "sale.order", ("invoice_ids",), order_id, "sales order")
                if "invoice_ids" not in after:
                    return {**after, "note": after.get("note", "The invoice was made, but this user cannot see it.")}
                made = [invoice_id for invoice_id in after["invoice_ids"] if invoice_id not in before]
                if not made:
                    raise OdooError(f"Odoo made no new invoice for {order['name']}.")
                return await _done(odoo, _invoice, made[0])

        super().__init__(handler=_invoice_sales_order, **kwargs)


# ---------------------------------------------------------------------------
# Tools: invoices
# ---------------------------------------------------------------------------

InvoiceKind = Literal["customer_invoice", "customer_credit_note", "vendor_bill", "vendor_credit_note"]
_MOVE_TYPES: dict[str, str] = {
    "customer_invoice": "out_invoice",
    "customer_credit_note": "out_refund",
    "vendor_bill": "in_invoice",
    "vendor_credit_note": "in_refund",
}
_INVOICE: Columns = (
    "name",
    "move_type",
    "state",
    "payment_state",
    "partner_id",
    "invoice_date",
    "invoice_date_due",
    "ref",
    "invoice_origin",
    "currency_id",
    "amount_untaxed",
    "amount_tax",
    "amount_total",
    "amount_residual",
    "invoice_user_id",
    "journal_id",
    "company_id",
)
_INVOICE_DETAIL: Columns = (
    *_INVOICE,
    "date",
    "payment_reference",
    "invoice_payment_term_id",
    "reversed_entry_id",
    "narration",
)
_INVOICE_LINE: Columns = (
    "product_id",
    "name",
    "display_type",
    "quantity",
    "product_uom_id",
    "price_unit",
    "discount",
    "*tax_ids",
    "account_id",
    "price_subtotal",
    "price_total",
)


async def _invoice(odoo: _Odoo, invoice_id: int) -> dict[str, Any]:
    invoice = await _one(odoo, "account.move", _INVOICE_DETAIL, invoice_id, "invoice")
    if invoice["move_type"] not in _MOVE_TYPES.values():
        raise ValueError(f"The record {invoice_id} of account.move is not an invoice: it is {invoice['move_type']!r}.")
    columns = await _columns(odoo, "account.move.line", _INVOICE_LINE)
    # The others are what the invoice posts to the tax and customer accounts.
    kinds = ["product", "line_section", "line_subsection", "line_note"]
    lines = await _records(
        odoo,
        "account.move.line",
        columns,
        [["move_id", "=", invoice_id], "|", ["display_type", "=", False], ["display_type", "in", kinds]],
        order="sequence, id",
        limit=_MAX_LINES + 1,
        what=f"reading the lines of invoice {invoice_id}",
    )
    return {**invoice, "lines": lines[:_MAX_LINES], **({"more_lines": True} if len(lines) > _MAX_LINES else {})}


async def _invoice_header(odoo: _Odoo, invoice_id: int) -> dict[str, Any]:
    invoice = await _one(odoo, "account.move", _INVOICE, invoice_id, "invoice")
    if invoice["move_type"] not in _MOVE_TYPES.values():
        raise ValueError(f"The record {invoice_id} of account.move is not an invoice: it is {invoice['move_type']!r}.")
    odoo.work_in(invoice["company_id"] and invoice["company_id"]["id"])
    return invoice


def _call_it(invoice: dict[str, Any]) -> str:
    """What to call an invoice in a message. A draft has no number yet."""
    name = invoice["name"]
    return f"invoice {name}" if name and name != "/" else f"draft invoice {invoice['id']}"


class OdooListInvoices(_OdooReadTool):
    name: str = "odoo_list_invoices"
    description: str | None = (
        "Search the invoices, vendor bills and credit notes of Odoo, newest first, by kind, customer or supplier, "
        "status, payment or date. amount_residual is what is left to pay. They come without their lines."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_invoices(
            kind: InvoiceKind | None = Field(None, description="All of them by default."),
            search: str | None = Field(None, description="Text in the number, the reference or the contact."),
            status: Literal["draft", "posted", "cancelled"] | None = Field(None, description="'posted' is validated."),
            unpaid: bool = Field(False, description="Only validated ones with something left to pay."),
            overdue: bool = Field(False, description="Only unpaid ones whose due date has passed."),
            partner_id: int | None = _optional_id("Customer or supplier, the people in it included."),
            date_from: str | None = _since("Dated"),
            date_to: str | None = _until("Dated"),
            limit: int = _limit(),
            offset: int = _offset(),
            company_id: int | None = _company(),
        ) -> Any:
            kinds = [_MOVE_TYPES[kind]] if kind else list(_MOVE_TYPES.values())
            owed = [["state", "=", "posted"], ["payment_state", "in", ["not_paid", "partial"]]]
            async with _Odoo(self, company_id=company_id) as odoo:
                today = datetime.now(odoo.zone or UTC).date().isoformat()
                domain = _all_of(
                    ["move_type", "in", kinds],
                    _text_in(search, "name", "ref", "partner_id"),
                    ["state", "=", "cancel" if status == "cancelled" else status] if status else None,
                    owed if unpaid or overdue else None,
                    ["invoice_date_due", "<", today] if overdue else None,
                    _is("partner_id", partner_id, "child_of"),
                    _during(odoo, "invoice_date", date_from, date_to, time_of_day=False),
                )
                columns = await _columns(odoo, "account.move", _INVOICE)
                order = "invoice_date desc, id desc"
                return await _page(odoo, "account.move", columns, domain, order=order, limit=limit, offset=offset)

        super().__init__(handler=_list_invoices, **kwargs)


class OdooGetInvoice(_OdooReadTool):
    name: str = "odoo_get_invoice"
    description: str | None = "Get an Odoo invoice, vendor bill or credit note with its lines and what is left to pay."

    def __init__(self, **kwargs: Any) -> None:
        async def _get_invoice(invoice_id: int = _identifier("invoice")) -> Any:
            async with _Odoo(self) as odoo:
                return await _invoice(odoo, invoice_id)

        super().__init__(handler=_get_invoice, **kwargs)


class OdooCreateInvoice(_OdooTool):
    name: str = "odoo_create_invoice"
    description: str | None = (
        "Create a draft invoice, vendor bill or credit note in Odoo. It has no number and no accounting effect until "
        "odoo_post_invoice validates it. To invoice a sales order use odoo_invoice_sales_order, and to correct a "
        "validated invoice odoo_create_credit_note."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_invoice(
            kind: InvoiceKind = Field(...),
            partner_id: int = _identifier("customer or supplier, from odoo_list_contacts"),
            lines: list[OdooInvoiceLine] = Field(..., min_length=1, max_length=100),
            invoice_date: str | None = Field(
                None, description="Date of the invoice (YYYY-MM-DD). A vendor bill needs it to be validated."
            ),
            due_date: str | None = Field(None, description="Due date (YYYY-MM-DD). By default, from the terms."),
            ref: str | None = Field(None, description="Reference. In a vendor bill, the supplier's own number."),
            payment_term_id: int | None = _optional_id("Payment terms, from the model account.payment.term."),
            journal_id: int | None = _optional_id("Journal, from the model account.journal."),
            currency: str | None = Field(None, description="Code of the currency, e.g. 'USD'."),
            note: str | None = Field(None, description="Terms and conditions printed on it."),
            company_id: int | None = _company(),
        ) -> Any:
            if due_date is not None and payment_term_id is not None:
                raise ValueError("Give due_date or payment_term_id, not both.")
            async with _Odoo(self, company_id=company_id) as odoo:
                values = await _named_values(
                    odoo,
                    "account.move",
                    {
                        "move_type": _MOVE_TYPES[kind],
                        "partner_id": partner_id,
                        "invoice_date": invoice_date,
                        "invoice_date_due": due_date,
                        "invoice_payment_term_id": payment_term_id,
                        "ref": ref,
                        "journal_id": journal_id,
                        "currency_id": await _currency(odoo, currency),
                        "narration": note,
                    },
                )
                if due_date is not None:
                    values["invoice_payment_term_id"] = False  # the customer's terms would set another date
                values["invoice_line_ids"] = [
                    [0, 0, await _line_values(odoo, "account.move.line", line)] for line in lines
                ]
                invoice_id = await _create(odoo, "account.move", values, "the draft invoice")
                return await _done(odoo, _invoice, invoice_id)

        super().__init__(handler=_create_invoice, **kwargs)


async def _currency(odoo: _Odoo, code: str | None) -> int | None:
    if code is None:
        return None
    domain = [["name", "=", code.strip().upper()]]
    found = await odoo.call("res.currency", "search_read", domain=domain, fields=["name"], what="reading currencies")
    if not found:
        raise ValueError(f"The currency {code!r} is not active in Odoo.")
    return found[0]["id"]


class OdooPostInvoice(_OdooTool):
    name: str = "odoo_post_invoice"
    description: str | None = (
        "Validate a draft invoice, vendor bill or credit note in Odoo. It gets its final number and enters the "
        "accounts, and depending on the country and the company's settings it is reported to the tax agency. It "
        "cannot be deleted afterwards. It is not emailed: odoo_send_invoice does that."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _post_invoice(invoice_id: int = _identifier("draft invoice")) -> Any:
            async with _Odoo(self) as odoo:
                invoice = await _invoice_header(odoo, invoice_id)
                if invoice["state"] != "draft":
                    raise ValueError(f"Invoice {invoice['name']} is not a draft: its status is {invoice['state']!r}.")
                what = f"validating draft invoice {invoice_id}"
                await odoo.call("account.move", "action_post", [invoice_id], writes=True, what=what)
                posted = await _after(odoo, "account.move", _INVOICE, invoice_id, "invoice")
            if posted.get("state", "posted") != "posted":
                raise OdooError(f"Odoo did not validate draft invoice {invoice_id}: its status is {posted['state']!r}.")
            return posted

        super().__init__(handler=_post_invoice, **kwargs)


class OdooSendInvoice(_OdooTool):
    name: str = "odoo_send_invoice"
    description: str | None = (
        "Email a validated customer invoice or credit note to the customer: the PDF, with the company's own template, "
        "and the electronic formats the company has turned on. The email leaves at once and cannot be taken back."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _send_invoice(invoice_id: int = _identifier("validated invoice")) -> Any:
            async with _Odoo(self) as odoo:
                invoice = await _invoice_header(odoo, invoice_id)
                if invoice["move_type"] not in ("out_invoice", "out_refund"):
                    raise ValueError("Only customer invoices and credit notes can be sent.")
                if invoice["state"] != "posted":
                    raise ValueError(f"The {_call_it(invoice)} is not validated: its status is {invoice['state']!r}.")
                email = await _email_of(odoo, invoice["partner_id"])
                await _email_invoice(odoo, invoice_id, _call_it(invoice))
                sent = await _after(odoo, "account.move", _INVOICE, invoice_id, "invoice")
            return {**sent, "sent_to": email}

        super().__init__(handler=_send_invoice, **kwargs)


async def _email_invoice(odoo: _Odoo, invoice_id: int, name: str) -> None:
    """The form that sends an invoice is another model in 16, 17 and since 18."""
    what = f"sending {name}"
    active = {"active_model": "account.move", "active_ids": [invoice_id], "active_id": invoice_id}
    if odoo.session.major < 17:
        form = await _email_form(odoo, "account.move", "action_invoice_sent", invoice_id, name)
        await _post_template(odoo, "account.move", invoice_id, form, name)
    elif odoo.session.major == 17:
        form = {**await _email_form(odoo, "account.move", "action_send_and_print", invoice_id, name), **active}
        fields = await odoo.describe("account.move.send")
        # By email and nothing else: printed letters are paid.
        ways = {"checkbox_send_mail": True, "checkbox_download": False, "checkbox_send_by_post": False}
        values = {way: on for way, on in ways.items() if way in fields}
        wizard = await _create(odoo, "account.move.send", values, f"the email of {name}", **form)
        await odoo.call("account.move.send", "action_send_and_print", [wizard], context=form, writes=True, what=what)
    else:
        values = {"sending_methods": ["email"]}
        wizard = await _create(odoo, "account.move.send.wizard", values, f"the email of {name}", **active)
        await odoo.call(
            "account.move.send.wizard", "action_send_and_print", [wizard], context=active, writes=True, what=what
        )


_PAYMENT: Columns = (
    "name",
    "state",
    "payment_type",
    "partner_id",
    "amount",
    "currency_id",
    "date",
    "journal_id",
    "memo|ref",
)


class OdooRegisterPayment(_OdooTool):
    name: str = "odoo_register_payment"
    description: str | None = (
        "Record in Odoo that a validated invoice or vendor bill has been paid, in full or in part, and match them. "
        "It is accounting only: it moves no money."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _register_payment(
            invoice_id: int = _identifier("validated invoice"),
            amount: float | None = Field(
                None, gt=0, description="In the currency of the invoice. By default, all that is left to pay."
            ),
            payment_date: str | None = Field(None, description="Day it was paid (YYYY-MM-DD). Today by default."),
            journal_id: int | None = _optional_id(
                "Bank or cash journal, from the model account.journal. By default, Odoo's first one."
            ),
            memo: str | None = Field(None, description="Reference of the payment. By default, the invoice's."),
        ) -> Any:
            async with _Odoo(self) as odoo:
                invoice = await _invoice_header(odoo, invoice_id)
                left = invoice["amount_residual"]
                if invoice["state"] != "posted":
                    raise ValueError(f"The {_call_it(invoice)} is not validated: its status is {invoice['state']!r}.")
                if invoice["payment_state"] not in ("not_paid", "partial") or not left:
                    raise ValueError(
                        f"The {_call_it(invoice)} has nothing left to pay: it is {invoice['payment_state']!r}."
                    )
                if amount is not None and amount > left:
                    raise ValueError(f"The {_call_it(invoice)} only has {left} left to pay, less than {amount}.")
                active = {"active_model": "account.move", "active_ids": [invoice_id], "active_id": invoice_id}
                values = {
                    # Always given: since 18 Odoo proposes the next instalment and not the whole.
                    "amount": amount if amount is not None else left,
                    "payment_date": _day(payment_date).isoformat() if payment_date is not None else None,
                    "journal_id": journal_id,
                    "communication": memo,
                }
                values = {name: value for name, value in values.items() if value is not None}
                payment_of = f"the payment of {_call_it(invoice)}"
                wizard = await _create(odoo, "account.payment.register", values, payment_of, **active)
                what = f"registering {payment_of}"
                opened = await odoo.call(
                    "account.payment.register",
                    "action_create_payments",
                    [wizard],
                    context=active,
                    writes=True,
                    what=what,
                )
                payment_id = opened.get("res_id") if isinstance(opened, dict) else None
                payment = await _after(odoo, "account.payment", _PAYMENT, payment_id, "payment") if payment_id else None
                paid = await _after(odoo, "account.move", _INVOICE, invoice_id, "invoice")
            return {"payment": payment, "invoice": paid}

        super().__init__(handler=_register_payment, **kwargs)


class OdooCreateCreditNote(_OdooTool):
    name: str = "odoo_create_credit_note"
    description: str | None = (
        "Create the draft credit note that reverses a validated Odoo invoice or vendor bill in full. To credit only a "
        "part, change its lines with odoo_update_records before validating it with odoo_post_invoice."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_credit_note(
            invoice_id: int = _identifier("validated invoice"),
            reason: str = Field(..., min_length=1, description="Why it is corrected. It is printed on it."),
            credit_note_date: str | None = Field(None, description="Date (YYYY-MM-DD). Today by default."),
        ) -> Any:
            async with _Odoo(self) as odoo:
                invoice = await _invoice_header(odoo, invoice_id)
                if invoice["move_type"] not in ("out_invoice", "in_invoice") or invoice["state"] != "posted":
                    raise ValueError(f"The {_call_it(invoice)} is not a validated invoice or bill.")
                active = {"active_model": "account.move", "active_ids": [invoice_id], "active_id": invoice_id}
                journal = invoice["journal_id"]["id"]
                values: dict[str, Any] = {"reason": reason, "journal_id": journal}
                if credit_note_date is not None:
                    values["date"] = _day(credit_note_date).isoformat()
                note_of = f"the credit note of {_call_it(invoice)}"
                wizard = await _create(odoo, "account.move.reversal", values, note_of, **active)
                opened = await odoo.call(
                    "account.move.reversal",
                    "reverse_moves",
                    [wizard],
                    context=active,
                    writes=True,
                    what=f"creating {note_of}",
                )
                note_id = opened.get("res_id") if isinstance(opened, dict) else None
                if not note_id:
                    raise OdooError(f"Odoo did not say which credit note it made for {_call_it(invoice)}. Look for it.")
                return await _done(odoo, _invoice, note_id)

        super().__init__(handler=_create_credit_note, **kwargs)


# ---------------------------------------------------------------------------
# Tools: products and stock
# ---------------------------------------------------------------------------

_PRODUCT: Columns = (
    "display_name",
    "name",
    "default_code",
    "barcode",
    "type|detailed_type",
    "is_storable",
    "lst_price",
    "standard_price",
    "currency_id",
    "uom_id",
    "categ_id",
    "sale_ok",
    "purchase_ok",
    "qty_available",
    "virtual_available",
    "*taxes_id",
    "product_tmpl_id",
    "active",
    "company_id",
)


async def _product_columns(odoo: _Odoo) -> list[_Column]:
    """Until 17 there are two fields, and only ``detailed_type`` tells the products with stock."""
    old = "detailed_type" in await odoo.describe("product.product")
    wanted = tuple("detailed_type" if old and column.startswith("type|") else column for column in _PRODUCT)
    return await _columns(odoo, "product.product", wanted)


class OdooListProducts(_OdooReadTool):
    name: str = "odoo_list_products"
    description: str | None = (
        "Search the products and services of Odoo, each variant apart, with their price, cost and stock. "
        "qty_available is what is in the warehouses, and virtual_available what will be once pending moves are done. "
        "Their ids are the ones that orders and invoices take."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_products(
            search: str | None = Field(None, description="Text in the name or in the internal reference."),
            reference: str | None = Field(None, description="Exact internal reference (SKU) or barcode."),
            category_id: int | None = _optional_id("Category and those inside it, from product.category."),
            can_be: Literal["sold", "purchased"] | None = Field(None),
            low_stock: float | None = Field(None, description="Only those with this quantity available, or less."),
            include_archived: bool = _archived(),
            limit: int = _limit(),
            offset: int = _offset(),
            language: str | None = _language(),
            company_id: int | None = _company(),
        ) -> Any:
            async with _Odoo(self, company_id=company_id, language=language) as odoo:
                fields = await odoo.describe("product.product")
                stock = None
                if low_stock is not None:
                    if "qty_available" not in fields:
                        raise ValueError("This Odoo has no stock: the Inventory app is not installed.")
                    # A service never has stock, which does not mean it is running out.
                    kept = ["is_storable", "=", True] if "is_storable" in fields else ["detailed_type", "=", "product"]
                    stock = [["qty_available", "<=", low_stock], kept]
                domain = _all_of(
                    _text_in(search, "name", "default_code"),
                    ["|", ["default_code", "=", reference], ["barcode", "=", reference]] if reference else None,
                    _is("categ_id", category_id, "child_of"),
                    [{"sold": "sale_ok", "purchased": "purchase_ok"}[can_be], "=", True] if can_be else None,
                    stock,
                )
                columns = await _product_columns(odoo)
                return await _page(
                    odoo, "product.product", columns, domain, archived=include_archived, limit=limit, offset=offset
                )

        super().__init__(handler=_list_products, **kwargs)


def _product_values(odoo: _Odoo, given: dict[str, Any]) -> dict[str, Any]:
    names = {"price": "lst_price", "cost": "standard_price", "reference": "default_code", "category_id": "categ_id"}
    names |= {"can_be_sold": "sale_ok", "can_be_purchased": "purchase_ok", "tax_ids": "taxes_id"}
    names |= {"sales_description": "description_sale", "unit_id": "uom_id"}
    values = {names.get(name, name): value for name, value in given.items()}
    kind = values.pop("kind", None)
    if kind is not None and odoo.session.major < 18:
        values["detailed_type"] = {"stocked": "product", "consumable": "consu", "service": "service"}[kind]
    elif kind is not None:
        values["type"] = "service" if kind == "service" else "consu"
        if kind == "stocked":
            values["is_storable"] = True
    return values


async def _product(odoo: _Odoo, product_id: int) -> dict[str, Any]:
    try:
        columns = await _product_columns(odoo)
        found = await _records(
            odoo,
            "product.product",
            columns,
            [["id", "=", product_id]],
            archived=True,
            what=f"reading product {product_id}",
        )
        return found[0]
    except (OdooError, IndexError) as exc:
        return {"id": product_id, "note": f"The change was made, but the product could not be read afterwards: {exc}"}


class OdooCreateProduct(_OdooTool):
    name: str = "odoo_create_product"
    description: str | None = (
        "Create a product or a service in Odoo, without variants. Search first with odoo_list_products: Odoo accepts "
        "two with the same reference."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_product(
            name: str = Field(..., min_length=1),
            kind: Literal["stocked", "consumable", "service"] = Field(
                ..., description="'stocked' keeps count of its stock and needs the Inventory app."
            ),
            price: float | None = Field(None, ge=0, description="Sales price. 1 by default in Odoo."),
            cost: float | None = Field(None, ge=0),
            reference: str | None = Field(None, description="Internal reference (SKU)."),
            barcode: str | None = Field(None),
            category_id: int | None = _optional_id("Category, from the model product.category."),
            unit_id: int | None = _optional_id("Unit of measure, from the model uom.uom."),
            can_be_sold: bool = Field(True),
            can_be_purchased: bool = Field(True),
            tax_ids: list[int] | None = Field(None, description="Sales taxes, from account.tax. Yours by default."),
            sales_description: str | None = Field(None, description="Text added to it in quotations."),
            company_id: int | None = _optional_id("Company the product is only for. By default, all of them see it."),
        ) -> Any:
            given = {
                "name": name,
                "kind": kind,
                "price": price,
                "cost": cost,
                "reference": reference,
                "barcode": barcode,
                "category_id": category_id,
                "unit_id": unit_id,
                "can_be_sold": can_be_sold,
                "can_be_purchased": can_be_purchased,
                "tax_ids": tax_ids,
                "sales_description": sales_description,
                "company_id": self.company_id or company_id,
            }
            async with _Odoo(self, company_id=company_id) as odoo:
                values = await _named_values(odoo, "product.product", _product_values(odoo, given))
                product_id = await _create(odoo, "product.product", values, f"the product {name!r}")
                return await _product(odoo, product_id)

        super().__init__(handler=_create_product, **kwargs)


class OdooUpdateProduct(_OdooTool):
    name: str = "odoo_update_product"
    description: str | None = (
        "Change a product or service of Odoo. The fields left out keep their value. The name, the price and the "
        "category are shared by all the variants of the product. To change its stock use odoo_set_stock."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_product(
            product_id: int = _identifier("product, from odoo_list_products"),
            name: str | None = Field(None, min_length=1),
            price: float | None = Field(None, ge=0, description="Sales price."),
            cost: float | None = Field(None, ge=0),
            reference: str | None = Field(None, description="Internal reference (SKU)."),
            barcode: str | None = Field(None),
            category_id: int | None = _optional_id("Category, from the model product.category."),
            can_be_sold: bool | None = Field(None),
            can_be_purchased: bool | None = Field(None),
            tax_ids: list[int] | None = Field(None, description="Sales taxes, instead of the ones it has."),
            sales_description: str | None = Field(None, description="Text added to it in quotations."),
            language: str | None = Field(
                None,
                description="Language the name and the description are written in, e.g. 'es_ES'. The user's own "
                "by default.",
            ),
        ) -> Any:
            given = {
                "name": name,
                "price": price,
                "cost": cost,
                "reference": reference,
                "barcode": barcode,
                "category_id": category_id,
                "can_be_sold": can_be_sold,
                "can_be_purchased": can_be_purchased,
                "tax_ids": tax_ids,
                "sales_description": sales_description,
            }
            _changes(given)
            async with _Odoo(self, language=language) as odoo:
                values = await _named_values(odoo, "product.product", _product_values(odoo, given))
                await _to_change(odoo, "product.product", ("name",), product_id, "product")
                await _write(odoo, "product.product", product_id, values, "product")
                return await _product(odoo, product_id)

        super().__init__(handler=_update_product, **kwargs)


_QUANT: Columns = (
    "product_id",
    "location_id",
    "lot_id",
    "package_id",
    "owner_id",
    "quantity",
    "reserved_quantity",
    "available_quantity",
    "product_uom_id",
    "company_id",
)


class OdooListStock(_OdooReadTool):
    name: str = "odoo_list_stock"
    description: str | None = (
        "List the stock of Odoo by product, location and lot: what there is, what is reserved and what is free. "
        "Only what is in the company's own locations."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_stock(
            product_id: int | None = _optional_id("Product, from odoo_list_products."),
            search: str | None = Field(None, description="Text in the name or in the reference of the product."),
            location_id: int | None = _optional_id("Location and those inside it, from the model stock.location."),
            limit: int = _limit(),
            offset: int = _offset(),
            company_id: int | None = _company(),
        ) -> Any:
            domain = _all_of(
                ["location_id.usage", "=", "internal"],
                _is("product_id", product_id),
                _text_in(search, "product_id"),
                _is("location_id", location_id, "child_of"),
            )
            async with _Odoo(self, company_id=company_id) as odoo:
                columns = await _columns(odoo, "stock.quant", _QUANT)
                return await _page(odoo, "stock.quant", columns, domain, limit=limit, offset=offset)

        super().__init__(handler=_list_stock, **kwargs)


class OdooSetStock(_OdooTool):
    name: str = "odoo_set_stock"
    description: str | None = (
        "Correct the stock of a product in one location to the quantity counted, as an inventory adjustment. Odoo "
        "records the difference as a stock move, which changes the value of the inventory. It is not the way to "
        "receive or deliver an order. It refuses stock in packages or that belongs to someone else."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _set_stock(
            product_id: int = _identifier("product, from odoo_list_products"),
            location_id: int = _identifier("location, from odoo_list_stock or the model stock.location"),
            quantity: float = Field(..., ge=0, description="Quantity there is, not the difference."),
            lot_id: int | None = _optional_id("Lot or serial number, if the product has them."),
        ) -> Any:
            async with _Odoo(self) as odoo:
                location = await _one(
                    odoo, "stock.location", ("complete_name", "usage", "company_id"), location_id, "location"
                )
                if location["usage"] != "internal":
                    raise ValueError(f"{location['complete_name']} is not a location with stock of the company.")
                product = await _one(odoo, "product.product", ("display_name", "tracking"), product_id, "product")
                if product["tracking"] not in (None, "none") and lot_id is None:
                    raise ValueError(f"{product['display_name']} is tracked by lot or serial number: give lot_id.")
                odoo.work_in(location["company_id"] and location["company_id"]["id"])
                columns = await _columns(odoo, "stock.quant", _QUANT)
                domain = _all_of(
                    ["product_id", "=", product_id], ["location_id", "=", location_id], _is("lot_id", lot_id)
                )
                held = await _records(odoo, "stock.quant", columns, domain, what="reading the stock")
                # Odoo counts each of these apart, so the total would not be the quantity given.
                apart = [
                    quant
                    for quant in held
                    if quant["quantity"]
                    and (quant.get("package_id") or quant.get("owner_id") or quant.get("lot_id") and lot_id is None)
                ]
                if apart:
                    raise ValueError(
                        f"Nothing was changed. {sum(quant['quantity'] for quant in apart):g} of "
                        f"{product['display_name']} in {location['complete_name']} are in a package, belong to someone "
                        "else or have a lot, and this count would leave them out. Count them in Odoo, in the physical "
                        "inventory."
                    )
                counting = {"inventory_mode": True}
                values = {"product_id": product_id, "location_id": location_id, "inventory_quantity": quantity}
                if lot_id is not None:
                    values["lot_id"] = lot_id
                counted = f"the count of {product['display_name']}"
                quant_id = await _create(odoo, "stock.quant", values, counted, **counting)
                what = f"applying {counted}"
                opened = await odoo.call(
                    "stock.quant", "action_apply_inventory", [quant_id], context=counting, writes=True, what=what
                )
                if isinstance(opened, dict):
                    raise OdooError(
                        f"Odoo did not apply {counted}: something else moved it meanwhile. The count is waiting in "
                        "Inventory, under physical inventory."
                    )
                try:
                    stock = await _records(odoo, "stock.quant", columns, domain, what="reading the stock")
                except OdooError as exc:
                    return {"applied": quantity, "note": f"The count was applied, but not read afterwards: {exc}"}
            return {"applied": quantity, "stock": stock}

        super().__init__(handler=_set_stock, **kwargs)


# ---------------------------------------------------------------------------
# Tools: purchases
# ---------------------------------------------------------------------------

_PURCHASE: Columns = (
    "name",
    "state",
    "partner_id",
    "partner_ref",
    "date_order",
    "date_planned",
    "currency_id",
    "amount_untaxed",
    "amount_tax",
    "amount_total",
    "invoice_status",
    "receipt_status",
    "origin",
    "user_id",
    "company_id",
)
_PURCHASE_DETAIL: Columns = (*_PURCHASE, "payment_term_id", "note|notes", "*invoice_ids")
_PURCHASE_LINE: Columns = (
    "product_id",
    "name",
    "display_type",
    "product_qty",
    "product_uom_id|product_uom",
    "price_unit",
    "discount",
    "*tax_ids|taxes_id",
    "price_subtotal",
    "price_total",
    "date_planned",
    "qty_received",
    "qty_invoiced",
)


async def _purchase_order(odoo: _Odoo, order_id: int) -> dict[str, Any]:
    return await _with_lines(
        odoo,
        "purchase.order",
        _PURCHASE_DETAIL,
        order_id,
        "purchase order",
        "purchase.order.line",
        "order_id",
        _PURCHASE_LINE,
    )


class OdooListPurchaseOrders(_OdooReadTool):
    name: str = "odoo_list_purchase_orders"
    description: str | None = (
        "Search the requests for quotation and purchase orders of Odoo, newest first, by supplier, status or date. "
        "They come without their lines."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_purchase_orders(
            search: str | None = Field(None, description="Text in the number, the supplier or their reference."),
            status: Literal["request", "to_approve", "confirmed", "cancelled"] | None = Field(
                None, description="A request is not confirmed yet."
            ),
            partner_id: int | None = _optional_id("Supplier, the people in it included."),
            date_from: str | None = _since("Dated"),
            date_to: str | None = _until("Dated"),
            limit: int = _limit(),
            offset: int = _offset(),
            company_id: int | None = _company(),
        ) -> Any:
            states = {
                "request": ["draft", "sent"],
                "to_approve": ["to approve"],
                "confirmed": ["purchase", "done"],  # 'done' is a locked order, until version 18
                "cancelled": ["cancel"],
            }
            async with _Odoo(self, company_id=company_id) as odoo:
                domain = _all_of(
                    _text_in(search, "name", "partner_ref", "partner_id"),
                    ["state", "in", states[status]] if status else None,
                    _is("partner_id", partner_id, "child_of"),
                    _during(odoo, "date_order", date_from, date_to, time_of_day=True),
                )
                columns = await _columns(odoo, "purchase.order", _PURCHASE)
                order = "date_order desc, id desc"
                return await _page(odoo, "purchase.order", columns, domain, order=order, limit=limit, offset=offset)

        super().__init__(handler=_list_purchase_orders, **kwargs)


class OdooGetPurchaseOrder(_OdooReadTool):
    name: str = "odoo_get_purchase_order"
    description: str | None = (
        "Get an Odoo purchase order with its lines, what has been received and billed, and its vendor bills."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _get_purchase_order(order_id: int = _identifier("purchase order")) -> Any:
            async with _Odoo(self) as odoo:
                return await _purchase_order(odoo, order_id)

        super().__init__(handler=_get_purchase_order, **kwargs)


class OdooCreatePurchaseOrder(_OdooTool):
    name: str = "odoo_create_purchase_order"
    description: str | None = (
        "Create a draft request for quotation to a supplier in Odoo, with the supplier's prices unless given. "
        "Nothing is sent, and odoo_confirm_purchase_order turns it into an order."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_purchase_order(
            partner_id: int = _identifier("supplier, from odoo_list_contacts"),
            lines: list[OdooOrderLine] = Field(..., min_length=1, max_length=100),
            partner_ref: str | None = Field(None, description="The supplier's own reference."),
            origin: str | None = Field(None, description="What it is for, e.g. the number of a sales order."),
            note: str | None = Field(None, description="Terms and conditions printed on it."),
            company_id: int | None = _company(),
        ) -> Any:
            async with _Odoo(self, company_id=company_id) as odoo:
                details = {
                    "partner_id": partner_id,
                    "partner_ref": partner_ref,
                    "origin": origin,
                    "note|notes": note,
                }
                values = await _named_values(odoo, "purchase.order", details)
                values["order_line"] = [[0, 0, await _line_values(odoo, "purchase.order.line", line)] for line in lines]
                order_id = await _create(odoo, "purchase.order", values, "the purchase order")
                return await _done(odoo, _purchase_order, order_id)

        super().__init__(handler=_create_purchase_order, **kwargs)


class OdooConfirmPurchaseOrder(_OdooTool):
    name: str = "odoo_confirm_purchase_order"
    description: str | None = (
        "Confirm an Odoo request for quotation, which commits the company to buy and creates the expected receipt. "
        "With double approval on, a large one is left 'to approve'. The supplier is not emailed."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _confirm_purchase_order(order_id: int = _identifier("request for quotation")) -> Any:
            async with _Odoo(self) as odoo:
                order = await _one(odoo, "purchase.order", _PURCHASE, order_id, "purchase order")
                if order["state"] not in ("draft", "sent"):
                    raise ValueError(f"{order['name']} is not a request any more: its status is {order['state']!r}.")
                odoo.work_in(order["company_id"] and order["company_id"]["id"])
                what = f"confirming {order['name']}"
                await odoo.call("purchase.order", "button_confirm", [order_id], writes=True, what=what)
                return await _done(odoo, _purchase_order, order_id)

        super().__init__(handler=_confirm_purchase_order, **kwargs)


# ---------------------------------------------------------------------------
# Tools: projects
# ---------------------------------------------------------------------------

_PROJECT: Columns = (
    "name",
    "partner_id",
    "user_id",
    "stage_id",
    "last_update_status",
    "date_start",
    "date",
    "task_count",
    "allocated_hours",
    "active",
    "company_id",
)
_TASK: Columns = (
    "name",
    "project_id",
    "stage_id",
    "state|kanban_state",
    "*user_ids",
    "partner_id",
    "date_deadline",
    "priority",
    "*tag_ids",
    "parent_id",
    "allocated_hours|planned_hours",
    "effective_hours",
    "create_date",
    "date_last_stage_update",
    "active",
    "company_id",
)


class OdooListProjects(_OdooReadTool):
    name: str = "odoo_list_projects"
    description: str | None = "Search the projects of Odoo, with their customer, manager, dates and number of tasks."

    def __init__(self, **kwargs: Any) -> None:
        async def _list_projects(
            search: str | None = Field(None, description="Text in the name or in the customer."),
            user_id: int | None = _optional_id("Project manager, from odoo_list_users."),
            include_archived: bool = _archived(),
            limit: int = _limit(),
            offset: int = _offset(),
            company_id: int | None = _company(),
        ) -> Any:
            domain = _all_of(_text_in(search, "name", "partner_id"), _is("user_id", user_id))
            async with _Odoo(self, company_id=company_id) as odoo:
                columns = await _columns(odoo, "project.project", _PROJECT)
                return await _page(
                    odoo, "project.project", columns, domain, archived=include_archived, limit=limit, offset=offset
                )

        super().__init__(handler=_list_projects, **kwargs)


class OdooListTasks(_OdooReadTool):
    name: str = "odoo_list_tasks"
    description: str | None = (
        "Search the tasks of Odoo projects, by project, stage, person, deadline or whether they are still open. "
        "One by its id comes with its description."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_tasks(
            task_id: int | None = _optional_id("Only this task, with its description."),
            search: str | None = Field(None, description="Text in the title."),
            status: Literal["open", "closed", "all"] = Field(
                "open", description="A closed one is done or cancelled, or in version 16 in a folded stage."
            ),
            project_id: int | None = _optional_id("Project, from odoo_list_projects."),
            stage_id: int | None = _optional_id("Stage, from the model project.task.type."),
            user_id: int | None = _optional_id("Person it is assigned to, from odoo_list_users."),
            partner_id: int | None = _optional_id("Customer, the people in it included."),
            due_from: str | None = _since("Due"),
            due_to: str | None = _until("Due"),
            limit: int = _limit(),
            offset: int = _offset(),
            company_id: int | None = _company(),
        ) -> Any:
            async with _Odoo(self, company_id=company_id) as odoo:
                fields = await odoo.describe("project.task")
                closed: list[Any] | None = None
                if status != "all" and task_id is None:
                    inside = status == "closed"
                    if "state" in fields:
                        closed = ["state", "in" if inside else "not in", ["1_done", "1_canceled"]]
                    elif inside:
                        closed = ["stage_id.fold", "=", True]
                    else:
                        closed = ["|", ["stage_id", "=", False], ["stage_id.fold", "=", False]]
                with_time = fields["date_deadline"]["type"] == "datetime"
                domain = _all_of(
                    _is("id", task_id),
                    _is("name", search, "ilike"),
                    closed,
                    _is("project_id", project_id),
                    _is("stage_id", stage_id),
                    ["user_ids", "in", [user_id]] if user_id is not None else None,
                    _is("partner_id", partner_id, "child_of"),
                    _during(odoo, "date_deadline", due_from, due_to, time_of_day=with_time),
                )
                wanted = (*_TASK, "description", "*child_ids") if task_id is not None else _TASK
                columns = await _columns(odoo, "project.task", wanted)
                archived = task_id is not None
                return await _page(odoo, "project.task", columns, domain, archived=archived, limit=limit, offset=offset)

        super().__init__(handler=_list_tasks, **kwargs)


class OdooCreateTask(_OdooTool):
    name: str = "odoo_create_task"
    description: str | None = (
        "Create a task in an Odoo project. Odoo emails the people it is assigned to, and the customer if the project "
        "shares its tasks with them."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_task(
            project_id: int = _identifier("project, from odoo_list_projects"),
            name: str = Field(..., min_length=1, description="Title."),
            description: str | None = Field(None, description="Details, in plain text."),
            user_ids: list[int] | None = Field(None, description="People it is assigned to, from odoo_list_users."),
            deadline: str | None = Field(None, description="Due date (YYYY-MM-DD)."),
            stage_id: int | None = _optional_id("Stage, from the model project.task.type. The first one by default."),
            partner_id: int | None = _optional_id("Customer. The project's by default."),
            parent_task_id: int | None = _optional_id("Task it is a part of."),
            tag_ids: list[int] | None = Field(None, description="Tags, from the model project.tags."),
            important: bool = Field(False, description="Mark it with a star."),
        ) -> Any:
            async with _Odoo(self) as odoo:
                project = await _one(odoo, "project.project", ("name", "company_id"), project_id, "project")
                odoo.work_in(project["company_id"] and project["company_id"]["id"])
                values = await _named_values(
                    odoo,
                    "project.task",
                    {
                        "project_id": project_id,
                        "name": name,
                        "description": description,
                        # An empty list keeps Odoo from assigning it to the user of the key.
                        "user_ids": user_ids or [],
                        "date_deadline": deadline,
                        "stage_id": stage_id,
                        "partner_id": partner_id,
                        "parent_id": parent_task_id,
                        "tag_ids": tag_ids,
                        "priority": "1" if important else None,
                    },
                )
                task_id = await _create(odoo, "project.task", values, f"the task {name!r}")
                return await _after(odoo, "project.task", (*_TASK, "description"), task_id, "task")

        super().__init__(handler=_create_task, **kwargs)


#: The names of each status of a task in ``state``, since 17.
_TASK_STATES = {
    "in_progress": "01_in_progress",
    "changes_requested": "02_changes_requested",
    "approved": "03_approved",
    "done": "1_done",
    "cancelled": "1_canceled",
}


class OdooUpdateTask(_OdooTool):
    name: str = "odoo_update_task"
    description: str | None = (
        "Change a task of an Odoo project: move it to another stage, finish it, assign it or edit it. The fields left "
        "out keep their value. Odoo emails the people newly assigned, and some stages email the customer."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_task(
            task_id: int = _identifier("task"),
            name: str | None = Field(None, min_length=1, description="Title."),
            description: str | None = Field(None, description="Details in plain text, instead of the ones it has."),
            status: Literal["in_progress", "changes_requested", "approved", "done", "cancelled"] | None = Field(
                None, description="Since version 17. In 16 a task is done when it is in the last stage."
            ),
            stage_id: int | None = _optional_id("Stage, from the model project.task.type."),
            user_ids: list[int] | None = Field(None, description="People assigned, instead of the ones it has."),
            deadline: str | None = Field(None, description="Due date (YYYY-MM-DD)."),
            project_id: int | None = _optional_id("Move it to this project."),
            partner_id: int | None = _optional_id("Customer."),
            tag_ids: list[int] | None = Field(None, description="Tags, instead of the ones it has."),
            important: bool | None = Field(None, description="Mark it with a star, or take it away."),
        ) -> Any:
            given = {
                "name": name,
                "description": description,
                "state": _TASK_STATES[status] if status is not None else None,
                "stage_id": stage_id,
                "user_ids": user_ids,
                "date_deadline": deadline,
                "project_id": project_id,
                "partner_id": partner_id,
                "tag_ids": tag_ids,
                "priority": str(int(important)) if important is not None else None,
            }
            _changes(given)
            async with _Odoo(self) as odoo:
                if status is not None and "state" not in await odoo.describe("project.task"):
                    raise ValueError("The tasks of this Odoo have no status, only a stage: give stage_id.")
                values = await _named_values(odoo, "project.task", given)
                await _to_change(odoo, "project.task", ("name",), task_id, "task")
                await _write(odoo, "project.task", task_id, values, "task")
                return await _after(odoo, "project.task", (*_TASK, "description"), task_id, "task")

        super().__init__(handler=_update_task, **kwargs)


# ---------------------------------------------------------------------------
# Tools: the history of a record
# ---------------------------------------------------------------------------


async def _with_history(odoo: _Odoo, model: str, record_id: int) -> dict[str, Any]:
    """The name of a record that has a history. What follows is done in its company."""
    if "message_ids" not in await odoo.describe(model):
        raise ValueError(f"The records of {model} have no history of messages.")
    return await _to_change(odoo, model, ("display_name",), record_id, f"{model} record")


class OdooListMessages(_OdooReadTool, _AnyModel):
    name: str = "odoo_list_messages"
    description: str | None = (
        "Read the history of an Odoo record, newest first: the emails and messages with the customer, internal notes "
        "and, if asked, the changes Odoo writes down by itself."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _list_messages(
            model: str = _model_name(),
            record_id: int = _identifier("record"),
            include_changes: bool = Field(False, description="Return also the messages Odoo writes by itself."),
            limit: int = _limit(),
            offset: int = _offset(),
        ) -> Any:
            _open_model(self, model)
            async with _Odoo(self) as odoo:
                await _with_history(odoo, model, record_id)
                domain = _all_of(
                    ["model", "=", model],
                    ["res_id", "=", record_id],
                    None if include_changes else ["message_type", "!=", "notification"],
                )
                wanted = ("date", "author_id", "message_type", "subtype_id", "subject", "body", "email_from")
                columns = await _columns(odoo, "mail.message", wanted)
                order = "id desc"
                return await _page(odoo, "mail.message", columns, domain, order=order, limit=limit, offset=offset)

        super().__init__(handler=_list_messages, **kwargs)


async def _post(odoo: _Odoo, model: str, record_id: int, text: str, subtype: str, what: str, **extra: Any) -> int:
    # Until 16 Odoo takes the body as HTML, and later as text unless told otherwise.
    as_html = {"body_is_html": True} if odoo.session.major >= 17 else {}
    return _first_id(
        await odoo.call(
            model,
            "message_post",
            [record_id],
            body=_to_html(text),
            message_type="comment",
            subtype_xmlid=subtype,
            writes=True,
            what=what,
            **as_html,
            **extra,
        )
    )


class OdooAddNote(_AnyModel):
    name: str = "odoo_add_note"
    description: str | None = (
        "Write an internal note in the history of an Odoo record: a customer, an order, a task... Only the users of "
        "Odoo see it, and nobody is emailed."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _add_note(
            model: str = _model_name(),
            record_id: int = _identifier("record"),
            text: str = Field(..., min_length=1, description="Plain text."),
        ) -> Any:
            _open_model(self, model, write=True)
            async with _Odoo(self) as odoo:
                record = await _with_history(odoo, model, record_id)
                what = f"adding a note to {record['display_name']}"
                message_id = await _post(odoo, model, record_id, text, "mail.mt_note", what)
            return {"message_id": message_id, "record": {"id": record_id, "name": record["display_name"]}}

        super().__init__(handler=_add_note, **kwargs)


class OdooSendMessage(_AnyModel):
    name: str = "odoo_send_message"
    description: str | None = (
        "Send a message from an Odoo record, such as an order or a task, and leave it in its history. Odoo emails it "
        "to everyone who follows the record and to the contacts given. The customer may follow it or not, so give "
        "them in partner_ids if it is for them: the answer says who got it. It cannot be taken back."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _send_message(
            model: str = _model_name(),
            record_id: int = _identifier("record"),
            text: str = Field(..., min_length=1, description="Plain text."),
            subject: str | None = Field(None, description="Subject of the email."),
            partner_ids: list[int] | None = Field(
                None, max_length=50, description="Contacts to send it to, besides the followers."
            ),
        ) -> Any:
            _open_model(self, model, write=True)
            async with _Odoo(self) as odoo:
                record = await _with_history(odoo, model, record_id)
                extra: dict[str, Any] = {"subject": subject} if subject else {}
                if partner_ids:
                    await _check_exist(odoo, "res.partner", partner_ids)
                    extra["partner_ids"] = partner_ids
                what = f"sending a message from {record['display_name']}"
                message_id = await _post(odoo, model, record_id, text, "mail.mt_comment", what, **extra)
                try:
                    columns = await _columns(odoo, "mail.message", ("*notified_partner_ids",))
                    domain = [["id", "=", message_id]]
                    [sent] = await _records(odoo, "mail.message", columns, domain, what="reading the message")
                    notified = sent.get("notified_partner_ids")
                except (OdooError, ValueError):
                    notified = None
            name = {"id": record_id, "name": record["display_name"]}
            return {"message_id": message_id, "record": name, "notified": notified}

        super().__init__(handler=_send_message, **kwargs)


class OdooScheduleActivity(_AnyModel):
    name: str = "odoo_schedule_activity"
    description: str | None = (
        "Schedule an activity on an Odoo record: a call, a meeting, an email or something to do, for a user by a "
        "date. Odoo may email the user. A meeting is only a reminder: it is not put in a calendar."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _schedule_activity(
            model: str = _model_name(),
            record_id: int = _identifier("record"),
            kind: Literal["todo", "call", "email", "meeting"] = Field("todo"),
            summary: str = Field(..., min_length=1, description="What has to be done, in a line."),
            due_date: str = Field(..., description="Day it is due (YYYY-MM-DD)."),
            note: str | None = Field(None, description="Details, in plain text."),
            user_id: int | None = _optional_id("Who does it, from odoo_list_users. The user of the key by default."),
        ) -> Any:
            day = _day(due_date).isoformat()
            _open_model(self, model, write=True)
            async with _Odoo(self) as odoo:
                record = await _with_history(odoo, model, record_id)
                if "activity_ids" not in await odoo.describe(model):
                    raise ValueError(f"The records of {model} have no activities.")
                activity_id = _first_id(
                    await odoo.call(
                        model,
                        "activity_schedule",
                        [record_id],
                        act_type_xmlid=f"mail.mail_activity_data_{kind}",
                        date_deadline=day,
                        summary=summary,
                        note=_to_html(note) if note else "",
                        user_id=user_id or odoo.session.user_id,
                        writes=True,
                        what=f"scheduling an activity on {record['display_name']}",
                    )
                )
                wanted = ("summary", "activity_type_id", "date_deadline", "user_id", "note", "res_name")
                return await _after(odoo, "mail.activity", wanted, activity_id, "activity")

        super().__init__(handler=_schedule_activity, **kwargs)
