"""Google Ads tools over the Google Ads API (``https://googleads.googleapis.com``), and the Data Manager API for uploads.

Login. Each value is taken on its own, first match wins: tool field, ``Integration("google_ads")``, environment. The
environment is read only without an integration, so it never completes one.

- ``token``: Google OAuth access token with the scope ``https://www.googleapis.com/auth/adwords``. Uploading
  conversions also needs ``https://www.googleapis.com/auth/datamanager``. Env ``GOOGLE_ADS_ACCESS_TOKEN``.
- ``customer_id``: account to work on when a call names none. Tool field ``default_customer_id``, env
  ``GOOGLE_ADS_CUSTOMER_ID``.
- ``login_customer_id``: manager account the login enters through, when it does not reach the account directly. Env
  ``GOOGLE_ADS_LOGIN_CUSTOMER_ID``.

There is no developer token: Google retired them on 9 September 2026. What a login may do now depends on the Google Cloud
project that issued it (https://developers.google.com/google-ads/api/docs/api-policy/developer-token).

Money. Google counts in micros, a millionth of the currency unit. No tool here does: amounts go in and come out in the
currency of the account, and every answer with an amount says which one that is.

Spending. Nothing is created running. ``google_ads_enable`` is the only tool that starts anything, and raising a budget
needs ``allow_increase``, so an application can put an approval on those and leave the rest free.

Reading tools declare ``read_only``. The others change the account.
"""

import asyncio
import hashlib
import math
import os
import re
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ..core.tool import Tool
from ..errors import CredentialNotAvailable
from ..platform.integrations import Integration

if TYPE_CHECKING:
    import httpx

#: Released on 14 October 2026. Google stops serving it in November 2027, when every call fails with
#: UNSUPPORTED_VERSION: https://developers.google.com/google-ads/api/docs/sunset-dates
_API_VERSION = "v26"
_API = f"https://googleads.googleapis.com/{_API_VERSION}"
#: Google closed conversion uploads in the Google Ads API to new projects on 15 June 2026. This one replaces them.
_DATA_MANAGER = "https://datamanager.googleapis.com/v1"
_ACCESS_LEVELS = "https://developers.google.com/google-ads/api/docs/api-policy/access-levels"

_MAX_DETAILS = 1_500
_MAX_FAILURES = 10
_MAX_RETRIES = 2
#: Longest wait before trying again. Past it the error says how long Google asked for.
_MAX_WAIT = 10.0
#: Rows in a page of a search. Google does not let it be changed.
_PAGE = 10_000
#: How many times over what is there now an amount may go in one call. An amount in micros is a million times over.
_MAX_JUMP = 10

_CUSTOMER = re.compile(r"(?:customers/)?([0-9]{3}-?[0-9]{3}-?[0-9]{4})")
_RECOMMENDATION = re.compile(r"(?:customers/([0-9]+)/recommendations/)?([A-Za-z0-9_=~-]+)")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
#: Metrics in money that do not say their unit, neither in their name nor in Google's reference.
_UNSTATED_UNIT = re.compile(
    r"\bmetrics\.(?:average_cost|average_cp[a-z]|trueview_average_cpv|active_view_cpm|benchmark_average_max_cpc"
    r"|cost_per_[a-z0-9_]+|control_cost_per_[a-z0-9_]+|cost_converted_currency_per_[a-z0-9_]+"
    r"|cost_micros_(?:change_point_estimate|margin_of_error))\b"
)
#: Resources whose rows may be in a currency of their own.
_OWN_CURRENCY = {"currency_constant", "bidding_strategy", "accessible_bidding_strategy"}

DateRange = Literal[
    "TODAY",
    "YESTERDAY",
    "LAST_7_DAYS",
    "LAST_14_DAYS",
    "LAST_30_DAYS",
    "THIS_MONTH",
    "LAST_MONTH",
    "THIS_WEEK_MON_TODAY",
    "THIS_WEEK_SUN_TODAY",
    "LAST_WEEK_MON_SUN",
    "LAST_WEEK_SUN_SAT",
    "LAST_BUSINESS_WEEK",
]
Status = Literal["ENABLED", "PAUSED", "REMOVED"]
MatchType = Literal["EXACT", "PHRASE", "BROAD"]
Pin = Literal["HEADLINE_1", "HEADLINE_2", "HEADLINE_3", "DESCRIPTION_1", "DESCRIPTION_2"]
Bidding = Literal["MAXIMIZE_CLICKS", "MAXIMIZE_CONVERSIONS", "MAXIMIZE_CONVERSION_VALUE", "MANUAL_CPC"]
Consent = Literal["CONSENT_GRANTED", "CONSENT_DENIED"]
EventSource = Literal["WEB", "APP", "IN_STORE", "PHONE", "MESSAGE", "OTHER"]


class _Strategy(NamedTuple):
    field: str
    """The bidding scheme of a campaign."""
    limit: str
    """What can be set in it. Google wants it in the update mask even to leave it empty."""
    argument: str | None
    """The argument that sets `limit`."""


_BIDDING = {
    "MAXIMIZE_CLICKS": _Strategy("targetSpend", "cpcBidCeilingMicros", "max_cpc"),
    "MAXIMIZE_CONVERSIONS": _Strategy("maximizeConversions", "targetCpaMicros", "target_cpa"),
    "MAXIMIZE_CONVERSION_VALUE": _Strategy("maximizeConversionValue", "targetRoas", "target_roas"),
    "MANUAL_CPC": _Strategy("manualCpc", "enhancedCpcEnabled", None),
}
#: What Google calls the strategy of a campaign that already exists.
_CURRENT_BIDDING = {
    **_BIDDING,
    "TARGET_SPEND": _BIDDING["MAXIMIZE_CLICKS"],
    "TARGET_CPA": _Strategy("targetCpa", "targetCpaMicros", "target_cpa"),
    "TARGET_ROAS": _Strategy("targetRoas", "targetRoas", "target_roas"),
}


class GoogleAdsError(ValueError):
    """Google refused a request, or could not be reached."""

    def __init__(self, message: str, *, status: int | None = None, codes: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.status = status
        self.codes = tuple(codes)


# ---------------------------------------------------------------------------
# Login and names
# ---------------------------------------------------------------------------


class _Login:
    """Who asks, and the account it is about."""

    __slots__ = ("token", "customer", "manager")

    def __init__(self, token: str, customer: str | None, manager: str | None) -> None:
        self.token = token
        self.customer = customer
        self.manager = manager

    @property
    def account(self) -> str:
        return f"customers/{self.customer}"


def _customer(value: Any) -> str:
    match = _CUSTOMER.fullmatch(str(value).strip())
    if not match:
        raise ValueError(f"{value!r} is not a Google Ads customer ID. It has 10 digits, such as 123-456-7890.")
    return match.group(1).replace("-", "")


async def _login(
    tool: Any, customer_id: str | None = None, login_customer_id: str | None = None, *, needs_customer: bool = True
) -> _Login:
    connected = isinstance(tool.integration, Integration)
    given = await tool.integration.resolve() if connected and tool.token is None else {}

    def found(own: Any, key: str, env_var: str) -> str | None:
        value = own or given.get(key) or (None if connected else os.getenv(env_var))
        return str(value or "").strip() or None

    token = found(tool.token and tool.token.get_secret_value(), "token", "GOOGLE_ADS_ACCESS_TOKEN")
    if not token:
        error = CredentialNotAvailable(
            "Google Ads", missing=["token"], env_vars=[] if connected else ["GOOGLE_ADS_ACCESS_TOKEN"]
        )
        # That error lets the platform run the tool with a login of its own, which knows nothing of the settings of
        # this one: never when it has any, such as the account to work on or the most it may spend.
        settings = (tool.default_customer_id, tool.login_customer_id, getattr(tool, "max_daily_budget", None))
        raise ValueError(str(error)) if connected or any(settings) else error
    if not re.fullmatch(r"[\x21-\x7e]+", token):  # httpx would repeat it in its own error
        raise ValueError("The Google Ads token has characters no access token has. Check how it was set.")
    customer = customer_id or found(tool.default_customer_id, "customer_id", "GOOGLE_ADS_CUSTOMER_ID")
    manager = login_customer_id or found(tool.login_customer_id, "login_customer_id", "GOOGLE_ADS_LOGIN_CUSTOMER_ID")
    if needs_customer and not customer:
        raise ValueError(
            "Customer ID is required. Pass customer_id, set default_customer_id on the tool, or set "
            "GOOGLE_ADS_CUSTOMER_ID. google_ads_list_accounts shows the accounts this login can use."
        )
    return _Login(token, _customer(customer) if customer else None, _customer(manager) if manager else None)


#: Collection of each thing in a resource name, with what an ID of it looks like.
_IDS = {
    "campaigns": ("campaign", r"[0-9]+", "123"),
    "campaignBudgets": ("budget", r"[0-9]+", "123"),
    "adGroups": ("ad group", r"[0-9]+", "123"),
    "adGroupAds": ("ad", r"[0-9]+~[0-9]+", "123~456, the ad group and the ad"),
    "adGroupCriteria": ("keyword", r"[0-9]+~[0-9]+", "123~456, the ad group and the keyword"),
    "campaignCriteria": ("campaign negative keyword", r"[0-9]+~[0-9]+", "123~456, the campaign and the keyword"),
    "sharedCriteria": ("shared negative keyword", r"[0-9]+~[0-9]+", "123~456, the list and the keyword"),
    "sharedSets": ("negative keyword list", r"[0-9]+", "123"),
    "assetGroups": ("asset group", r"[0-9]+", "123"),
    "conversionActions": ("conversion action", r"[0-9]+", "123"),
    "geoTargetConstants": ("location", r"[0-9]+", "2724 for Spain. google_ads_search_locations finds them"),
}


def _id(login: _Login, collection: str, value: Any) -> str:
    """The ID in `value`, which may be a full resource name of the same account."""
    called, pattern, example = _IDS[collection]
    match = re.fullmatch(rf"(?:(?:customers/([0-9]+)/)?{collection}/)?({pattern})", str(value).strip())
    if not match:
        raise ValueError(f"{value!r} is not the ID of a {called}. It looks like {example}.")
    if match.group(1) and match.group(1) != login.customer:
        raise ValueError(f"The {called} {value} belongs to account {match.group(1)}, not to account {login.customer}.")
    return match.group(2)


def _name(login: _Login, collection: str, value: Any) -> str:
    """The resource name of `value`."""
    return f"{login.account}/{collection}/{_id(login, collection, value)}"


def _tail(resource_name: Any) -> str | None:
    """``customers/1/campaigns/2`` -> ``2``."""
    return str(resource_name).rsplit("/", 1)[-1] if resource_name else None


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------


def _micros(amount: float, what: str) -> int:
    """`amount` as Google takes it. Exact: an amount it cannot hold is refused, not rounded."""
    if not math.isfinite(amount) or not 0 < amount < 2**63 / 1_000_000:
        raise ValueError(f"{what} must be an amount over 0, in the currency of the account.")
    # repr is the shortest text of that number: 25.1 is 25.1, not 25.10000000000000142.
    micros = Fraction(repr(float(amount))) * 1_000_000
    if micros.denominator != 1:
        raise ValueError(f"{what} {amount} has more decimals than Google can take. Round it to the currency's cents.")
    return int(micros)


def _amount(micros: Any) -> float:
    return float(Decimal(str(micros)) / 1_000_000)


def _in_currency(value: Any) -> Any:
    """`value` with every amount in micros in the unit of its currency, and its name without ``Micros``.

    The few of those fields that are not money, such as ``locationFractionMicros``, are millionths too: they come out
    as a fraction of 1.
    """
    if isinstance(value, list):
        return [_in_currency(inner) for inner in value]
    if not isinstance(value, dict):
        return value
    shown: dict[str, Any] = {}
    for name, inner in value.items():
        if name.endswith("Micros") and isinstance(inner, str | int | float):
            short = name.removesuffix("Micros")
            # crossDeviceConversionsValue and crossDeviceConversionsValueMicros are two metrics.
            shown[f"{short}Amount" if short in value else short] = _amount(inner)
        else:
            shown[name] = _in_currency(inner)
    return shown


def _has_micros(value: Any) -> bool:
    if isinstance(value, dict):
        return any(name.endswith("Micros") or _has_micros(inner) for name, inner in value.items())
    return isinstance(value, list) and any(_has_micros(inner) for inner in value)


def _check_currency(asked: str | None, account: str) -> None:
    if asked and asked.strip().upper() != account:
        raise ValueError(
            f"Nothing was changed. The account works in {account}, not in {asked.strip().upper()}: convert the amount "
            f"and pass currency_code {account}."
        )


def _check_bid(micros: int, what: str, currency: str, budgets: Iterable[Any]) -> None:
    """Refuse a bid no campaign could want. It catches an amount given in micros, a million times over.

    `budgets` are what the campaigns may spend, a day or in all.
    """
    known = [int(budget) for budget in budgets if budget]
    if known and micros > min(known) * _MAX_JUMP:
        raise ValueError(
            f"Nothing was changed. {what} {_amount(micros):,.2f} {currency} is over {_MAX_JUMP} times the budget of "
            f"the campaign, {_amount(min(known)):,.2f} {currency}. Amounts are in {currency}, not in micros."
        )


def _check_limit(tool: Any, micros: int, currency: str) -> None:
    limit = tool.max_daily_budget
    if limit is not None and micros > _micros(limit, "max_daily_budget"):
        raise ValueError(
            f"Nothing was changed. {_amount(micros):,.2f} {currency} a day is over the most this tool may set, "
            f"{limit:,.2f}. Whoever configured it chose that limit."
        )


# ---------------------------------------------------------------------------
# Requests and answers
# ---------------------------------------------------------------------------


class _Failure(NamedTuple):
    code: str
    message: str
    operation: int | None
    """Which of the operations sent it is about."""


def _failure(error: dict[str, Any]) -> _Failure:
    """One of the errors Google nests in a GoogleAdsFailure."""
    code = str(next(iter((error.get("errorCode") or {}).values()), "UNKNOWN"))
    operation, path = None, []
    for element in (error.get("location") or {}).get("fieldPathElements") or []:
        name, index = str(element.get("fieldName", "")), element.get("index")
        if name in ("mutate_operations", "operations"):
            operation = int(index or 0)
        elif not name.endswith("_operation"):
            path.append(name if index is None else f"{name}[{index}]")
    text = str(error.get("message") or code)
    if path:
        text += f" Field: {'.'.join(path)}."
    trigger = next(iter((error.get("trigger") or {}).values()), None)
    if trigger not in (None, ""):
        text += f" Value: {str(trigger)[:100]!r}."
    details = error.get("details") or {}
    if policy := details.get("policyViolationDetails"):
        text += f" Policy: {policy.get('externalPolicyName')}. {policy.get('externalPolicyDescription') or ''}".rstrip()
    if topics := (details.get("policyFindingDetails") or {}).get("policyTopicEntries"):
        text += f" Policy topics: {', '.join(str(topic.get('topic')) for topic in topics)}."
    if minimum := details.get("budgetPerDayMinimumErrorDetails"):
        if floor := minimum.get("budgetPerDayMinimumMicros"):
            text += f" The minimum is {_amount(floor):,.2f} {minimum.get('currencyCode', '')} a day.".replace("  ", " ")
    if delay := (details.get("quotaErrorDetails") or {}).get("retryDelay"):
        text += f" Google asks to wait {delay}."
    return _Failure(code, text, operation)


def _failures(status: dict[str, Any]) -> list[_Failure]:
    """What went wrong according to a google.rpc.Status, in the shapes the two APIs use."""
    found: list[_Failure] = []
    for detail in status.get("details") or []:
        if not isinstance(detail, dict):
            continue
        found += [_failure(error) for error in detail.get("errors") or [] if isinstance(error, dict)]
        for violation in detail.get("fieldViolations") or []:
            text = f"{violation.get('field', '')}: {violation.get('description', '')}".strip(": ")
            found.append(_Failure(str(violation.get("reason") or "INVALID"), text, None))
        if str(detail.get("@type", "")).endswith("google.rpc.ErrorInfo") and detail.get("reason"):
            url = (detail.get("metadata") or {}).get("activationUrl")
            found.append(_Failure(str(detail["reason"]), f"Enable it at {url}." if url else "", None))
    return found


_LOGIN_AGAIN = "Google did not accept the login: the token expired or is wrong. Sign in again or renew the token."
_CENTS = "That amount has more decimals than the currency of the account has. Round it to the smallest unit."
_ADVICE = {
    "NOT_ADS_USER": "The Google user of this login has no Google Ads account. Sign in with one that does.",
    "OAUTH_TOKEN_INVALID": _LOGIN_AGAIN,
    "OAUTH_TOKEN_EXPIRED": _LOGIN_AGAIN,
    "OAUTH_TOKEN_REVOKED": _LOGIN_AGAIN,
    "OAUTH_TOKEN_DISABLED": _LOGIN_AGAIN,
    "ACCESS_TOKEN_SCOPE_INSUFFICIENT": (
        "The token lacks a permission. These tools need the scope https://www.googleapis.com/auth/adwords, and "
        "uploading conversions https://www.googleapis.com/auth/datamanager too. Sign in again granting them."
    ),
    "SERVICE_DISABLED": "The Google Cloud project behind this login has not enabled this API.",
    "USER_PERMISSION_DENIED": (
        "This login does not reach the account by itself. If it does through a manager account, pass that manager in "
        "login_customer_id. google_ads_list_accounts shows the accounts it can use."
    ),
    "INVALID_LOGIN_CUSTOMER_ID_SERVING_CUSTOMER_ID_COMBINATION": (
        "The manager account in login_customer_id does not manage that account. google_ads_list_accounts shows which do."
    ),
    "CUSTOMER_NOT_FOUND": "There is no such account. google_ads_list_accounts shows the ones this login can use.",
    "CUSTOMER_NOT_ENABLED": "The account is cancelled or was never finished setting up. It has to be opened first.",
    "CLOUD_PROJECT_NOT_APPROVED_FOR_PRODUCTION": (
        "The Google Cloud project behind this login only has test access to the Google Ads API. Signing in again does "
        f"not help: whoever owns the project asks Google for more. See {_ACCESS_LEVELS}."
    ),
    "DEVELOPER_TOKEN_NOT_APPROVED": (
        "The Google Cloud project behind this login has an access level that does not include this. Keyword ideas need "
        f"Basic access. See {_ACCESS_LEVELS}."
    ),
    "CUSTOMER_NOT_ALLOWLISTED_FOR_THIS_FEATURE": "Google only lets some accounts or projects use this.",
    "RESOURCE_EXHAUSTED": (
        "The Google Cloud project reached a quota of the API. The daily one depends on its access level: see "
        f"{_ACCESS_LEVELS}."
    ),
    "RESOURCE_TEMPORARILY_EXHAUSTED": "Too many requests in a short time. Wait before asking again.",
    "UNSUPPORTED_VERSION": (
        f"Google no longer serves {_API_VERSION} of its API, the one these tools use. Update Timbal."
    ),
    "REQUESTED_METRICS_FOR_MANAGER": (
        "This is a manager account, which has no metrics of its own. Ask for one of the accounts it manages: "
        "google_ads_list_accounts with manager_customer_id shows them."
    ),
    "NON_MULTIPLE_OF_MINIMUM_CURRENCY_UNIT": _CENTS,
    "BID_TOO_MANY_FRACTIONAL_DIGITS": _CENTS,
    "BUDGET_BELOW_PER_DAY_MINIMUM": "The budget is under the minimum Google asks for.",
    "DUPLICATE_CAMPAIGN_NAME": "Another campaign has that name. Names cannot repeat in an account.",
    "DUPLICATE_ADGROUP_NAME": "Another ad group of the campaign has that name.",
}


def _advice(status: int, codes: Iterable[str], what: str) -> str:
    """What to do about a refusal. `what` names what was asked for."""
    for code in codes:
        if code in _ADVICE:
            return _ADVICE[code]
    if status == 401:
        return _LOGIN_AGAIN
    if status == 403:
        return "This login may not do that in this account."
    if status == 404:
        return f"Google did not find {what}. If the ID is right, it may no longer serve {_API_VERSION}: update Timbal."
    if status == 409:
        return f"Something else was changing {what}. Read it again before trying again."
    if status == 429:
        return "Too many requests. Wait before asking again."
    if status >= 500:
        return "Google could not answer. Try again later."
    return f"Google refused the request for {what}."


def _explained(failures: Sequence[_Failure]) -> str:
    """The errors as text. The ones left out are counted."""
    lines = [f"{failure.code}: {failure.message}".rstrip(": ") for failure in failures[:_MAX_FAILURES]]
    text = " | ".join(dict.fromkeys(lines))
    if len(text) > _MAX_DETAILS:
        text = f"{text[:_MAX_DETAILS]}..."
    if len(failures) > _MAX_FAILURES:
        text += f" | and {len(failures) - _MAX_FAILURES} more"
    return text


def _first(problems: Sequence[str]) -> str:
    """What is wrong with the arguments. The problems left out are counted."""
    more = f" and {len(problems) - _MAX_FAILURES} more" if len(problems) > _MAX_FAILURES else ""
    return f"{'; '.join(problems[:_MAX_FAILURES])}{more}."


def _maybe_made(what: str) -> str:
    return f"The change to {what} may have been made: read it before trying again."


def _answered(response: "httpx.Response") -> Any:
    """The JSON of an answer, or None if it is something else."""
    try:
        return response.json() if response.content.strip() else {}
    except ValueError:
        return None


def _reported(response: "httpx.Response") -> dict[str, Any]:
    """The error object of an answer, or an empty one if it is not Google's JSON."""
    answer = _answered(response)
    if isinstance(answer, list) and answer:  # a stream wraps it in a list
        answer = answer[0]
    error = answer.get("error") if isinstance(answer, dict) else None
    return error if isinstance(error, dict) else {}


def _refusal(response: "httpx.Response", what: str, *, write: bool) -> GoogleAdsError:
    status, error = response.status_code, _reported(response)
    failures = _failures(error)
    codes = [failure.code for failure in failures]
    message = _advice(status, codes, what)
    if write and status >= 500:
        message += f" {_maybe_made(what)}"
    details = _explained(failures) or str(error.get("message") or "")[:_MAX_DETAILS]
    message += f" Google answered HTTP {status}{f': {details}' if details else '.'}"
    if request := response.headers.get("request-id"):
        message += f" (request {request[:60]})"
    return GoogleAdsError(message, status=status, codes=codes)


def _wait(response: "httpx.Response", attempt: int) -> float | None:
    """Seconds before asking again, or None when it is not worth it."""
    if response.status_code not in (429, 500, 502, 503, 504):
        return None
    asked = response.headers.get("retry-after", "")
    if response.status_code == 429:
        error = _reported(response)
        if any(failure.code == "RESOURCE_EXHAUSTED" for failure in _failures(error)):
            return None
        for detail in error.get("details") or []:
            for inner in (detail.get("errors") or []) if isinstance(detail, dict) else []:
                asked = str(_dig(inner, "details.quotaErrorDetails.retryDelay") or asked).removesuffix("s")
    try:
        wait = float(asked)
    except ValueError:
        wait = 2.0**attempt
    return wait if 0 <= wait <= _MAX_WAIT else None


async def _send(
    login: _Login,
    method: str,
    url: str,
    what: str,
    *,
    body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    write: bool = False,
) -> dict[str, Any]:
    """One call. A read is tried again when Google is busy, a write never is."""
    import httpx

    headers = {"Authorization": f"Bearer {login.token}"}
    if login.manager and url.startswith(_API):
        headers["login-customer-id"] = login.manager
    attempt = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=False) as client:
        while True:
            try:
                response = await client.request(method, url, params=params, json=body, headers=headers)
            except httpx.RequestError as exc:
                failure = f"Could not reach Google ({type(exc).__name__})."
                if write and not isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
                    failure = f"The connection to Google failed before it answered ({type(exc).__name__}). {_maybe_made(what)}"
                raise GoogleAdsError(failure) from None
            wait = None if write or attempt >= _MAX_RETRIES else _wait(response, attempt)
            if wait is None:
                break
            await asyncio.sleep(wait)
            attempt += 1
    if response.status_code >= 300:
        raise _refusal(response, what, write=write)
    answer = _answered(response)
    if not isinstance(answer, dict):
        problem = "What answered is not the Google Ads API."
        raise GoogleAdsError(f"{problem} {_maybe_made(what)}" if write else problem, status=response.status_code)
    return answer


async def _search(login: _Login, query: str, what: str) -> list[dict[str, Any]]:
    """The rows of a query, which always has a LIMIT of a page at most."""
    url = f"{_API}/{login.account}/googleAds:search"
    answer = await _send(login, "POST", url, what, body={"query": query})
    return [row for row in answer.get("results") or [] if isinstance(row, dict)]


class _Written(NamedTuple):
    names: list[str | None]
    """Resource name each operation left, or None. All None when Google only validated them."""
    failures: list[_Failure]
    """What went wrong with some operations. Only when they were not sent as all or nothing."""


async def _mutate(
    login: _Login,
    operations: list[dict[str, Any]],
    what: str,
    *,
    validate_only: bool,
    partial_failure: bool = False,
) -> _Written:
    """Make the changes, all or none unless `partial_failure`."""
    body: dict[str, Any] = {"mutateOperations": operations}
    if partial_failure:
        body["partialFailure"] = True
    if validate_only:
        body["validateOnly"] = True
    url = f"{_API}/{login.account}/googleAds:mutate"
    answer = await _send(login, "POST", url, what, body=body, write=not validate_only)
    names = [
        next((result.get("resourceName") for result in made.values() if isinstance(result, dict)), None)
        for made in answer.get("mutateOperationResponses") or []
    ]
    names += [None] * (len(operations) - len(names))
    failed = answer.get("partialFailureError") or {}
    failures = _failures(failed)
    if failed and not failures:
        failures = [_Failure("UNKNOWN", str(failed.get("message") or "Google does not say why."), None)]
    return _Written(names, failures)


def _done(validate_only: bool, result: dict[str, Any]) -> dict[str, Any]:
    if not validate_only:
        return result
    return {"validate_only": True, "note": "Google would accept this. Nothing was changed.", **result}


# ---------------------------------------------------------------------------
# Google Ads Query Language
# ---------------------------------------------------------------------------

_ESCAPES = {"\\": "\\\\", "'": "\\'", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _quoted(value: str) -> str:
    """A text in a query."""
    if any(not character.isprintable() and character not in _ESCAPES for character in value):
        raise ValueError(f"{value!r} has characters that cannot be used in a query.")
    return f"'{''.join(_ESCAPES.get(character, character) for character in value)}'"


def _containing(value: str) -> str:
    """The pattern of LIKE for the texts that contain `value`, whose wildcards are taken as they are."""
    literal = re.sub(r"([][%_])", r"[\1]", value)
    return _quoted(f"%{literal}%")


def _any_of(values: Iterable[str]) -> str:
    return f"IN ({', '.join(values)})"


def _day(value: str, what: str) -> date:
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(f"{what} {value!r} is not a date. Write it as 2026-01-31.") from None


def _during(date_range: str, start_date: str | None, end_date: str | None) -> tuple[str, str]:
    """The condition for a period, and how to call it."""
    if not start_date and not end_date:
        return f"segments.date DURING {date_range}", date_range
    if not start_date or not end_date:
        raise ValueError("start_date and end_date go together.")
    start, end = _day(start_date, "start_date"), _day(end_date, "end_date")
    if start > end:
        raise ValueError(f"start_date {start} is after end_date {end}.")
    return f"segments.date BETWEEN '{start}' AND '{end}'", f"{start} to {end}"


class _Asked(NamedTuple):
    """A query as someone wrote it, taken apart."""

    head: str
    resource: str
    limit: int | None
    parameters: str


def _parsed(query: str) -> _Asked:
    text = query.strip().rstrip(";").rstrip()
    # The same query with its texts blanked, so nothing inside them reads as a clause.
    bare = re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", lambda match: "_" * len(match.group()), text, flags=re.S)
    if "'" in bare or '"' in bare:
        raise ValueError("A text in the query is missing its closing quote.")
    source = re.search(r"\bFROM\s+([a-z_]+)", bare, re.I)
    if not re.match(r"SELECT\s", bare, re.I) or not source:
        raise ValueError(
            "That is not a query: write SELECT fields FROM resource, such as SELECT campaign.id, campaign.name FROM "
            "campaign. Queries only read. google_ads_list_fields shows the fields of a resource."
        )
    parameters = re.search(r"\bPARAMETERS\b.*", bare, re.I | re.S)
    end = parameters.start() if parameters else len(text)
    limit = re.search(r"\bLIMIT\s+([0-9]+)\s*$", bare[:end], re.I)
    head = text[: limit.start() if limit else end].rstrip()
    return _Asked(head, source.group(1).lower(), int(limit.group(1)) if limit else None, text[end:])


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------

_CURRENCY = "customer.currency_code"
_METRICS = (
    "metrics.impressions",
    "metrics.clicks",
    "metrics.cost_micros",
    "metrics.conversions",
    "metrics.conversions_value",
)


def _dig(row: Any, path: str) -> Any:
    """``_dig(row, "campaign.name")``, or None if any of it is missing."""
    for name in path.split("."):
        row = row.get(name) if isinstance(row, dict) else None
    return row


def _money(row: Any, path: str) -> float | None:
    micros = _dig(row, path)
    return None if micros is None else _amount(micros)


def _known(**values: Any) -> dict[str, Any]:
    """The values there are."""
    return {name: value for name, value in values.items() if value not in (None, "", [], {})}


def _whole(number: Any) -> int | None:
    """Google writes its long integers as text."""
    return None if number is None else int(number)


def _performance(row: dict[str, Any]) -> dict[str, Any]:
    """The metrics of a row.

    Averages are worked out from the cost, whose unit Google documents. It has them as metrics too, but its reference
    does not say whether those are in micros.
    """
    metrics = row.get("metrics") or {}
    impressions, clicks = int(metrics.get("impressions") or 0), int(metrics.get("clicks") or 0)
    cost, conversions = _amount(metrics.get("costMicros") or 0), float(metrics.get("conversions") or 0)
    value = float(metrics.get("conversionsValue") or 0)
    shown: dict[str, Any] = {"impressions": impressions, "clicks": clicks, "cost": cost}
    if impressions:
        shown["ctr"] = round(clicks / impressions, 4)
    if clicks:
        shown["average_cpc"] = round(cost / clicks, 4)
    shown |= {"conversions": round(conversions, 4), "conversions_value": round(value, 4)}
    if conversions:
        shown["cost_per_conversion"] = round(cost / conversions, 4)
    if cost:
        shown["roas"] = round(value / cost, 4)
    return shown


def _page(rows: list[Any], max_results: int, offset: int) -> tuple[list[Any], dict[str, Any]]:
    """The page asked for out of rows read from the first one, and where the next one starts if there is any."""
    end = offset + max_results
    return rows[offset:end], {"next_offset": end} if len(rows) > end else {}


async def _listed(
    login: _Login,
    key: str,
    shape: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    select: Iterable[str],
    source: str,
    where: Iterable[str] = (),
    order: str,
    max_results: int,
    offset: int,
    money: bool = True,
) -> dict[str, Any]:
    """A page of `source`. There is no OFFSET in the language: the rows before it are read and left out."""
    fields = [*select, _CURRENCY] if money else select
    query = f"SELECT {', '.join(fields)} FROM {source}"
    if conditions := " AND ".join(where):
        query += f" WHERE {conditions}"
    rows = await _search(login, f"{query} ORDER BY {order} LIMIT {offset + max_results + 1}", f"the list of {key}")
    page, more = _page(rows, max_results, offset)
    currency = _known(currency=_dig(rows[0], "customer.currencyCode")) if rows else {}
    return {"customer_id": login.customer, **currency, key: [shape(row) for row in page], **more}


class _Campaign(NamedTuple):
    name: str | None
    status: str | None
    daily: Any
    """What it may spend a day, in micros. None when it has a budget for all its days."""
    total: Any
    """What it may spend in all its days, in micros. None when it has a daily budget."""


async def _campaigns(login: _Login, ids: Iterable[str]) -> tuple[dict[str, _Campaign], str]:
    """The campaigns with those IDs and the currency of the account. Raises if one is missing."""
    asked = list(dict.fromkeys(ids))
    query = (
        f"SELECT campaign.id, campaign.name, campaign.status, campaign_budget.amount_micros, "
        f"campaign_budget.total_amount_micros, {_CURRENCY} FROM campaign WHERE campaign.id {_any_of(asked)} "
        f"LIMIT {len(asked)}"
    )
    rows = await _search(login, query, "the campaign")
    found = {
        str(_dig(row, "campaign.id")): _Campaign(
            _dig(row, "campaign.name"),
            _dig(row, "campaign.status"),
            _dig(row, "campaignBudget.amountMicros"),
            _dig(row, "campaignBudget.totalAmountMicros"),
        )
        for row in rows
    }
    if missing := [one for one in asked if one not in found]:
        raise ValueError(f"Nothing was changed. Account {login.customer} has no campaign {', '.join(missing)}.")
    return found, str(_dig(rows[0], "customer.currencyCode"))


async def _one_ad_group(login: _Login, ad_group: str) -> dict[str, Any]:
    query = (
        "SELECT ad_group.id, ad_group.name, ad_group.status, ad_group.cpc_bid_micros, ad_group.target_cpa_micros, "
        f"ad_group.target_roas, campaign.id, campaign.name, {_CURRENCY} FROM ad_group WHERE ad_group.id = {ad_group} "
        "LIMIT 1"
    )
    rows = await _search(login, query, f"the ad group {ad_group}")
    if not rows:
        raise ValueError(f"Nothing was changed. Account {login.customer} has no ad group {ad_group}.")
    return rows[0]


async def _check_ad_group_bids(
    login: _Login, row: dict[str, Any], currency_code: str | None, **bids: float | None
) -> dict[str, int]:
    """The amounts given in micros, once checked against the currency and the budget of the campaign."""
    currency = str(_dig(row, "customer.currencyCode"))
    _check_currency(currency_code, currency)
    amounts = {name: _micros(bid, name) for name, bid in bids.items() if bid is not None}
    if amounts:
        campaigns, _ = await _campaigns(login, [str(_dig(row, "campaign.id"))])
        for name, micros in amounts.items():
            _check_bid(micros, name, currency, [one.daily or one.total for one in campaigns.values()])
    return amounts


# ---------------------------------------------------------------------------
# Tools: arguments they share
# ---------------------------------------------------------------------------


def _customer_id() -> Any:
    return Field(None, description="Google Ads account to work on, e.g. 123-456-7890. The configured one if left out")


def _manager_id() -> Any:
    return Field(None, description="Manager account to enter through, if the login only reaches the account that way")


def _max_results(what: str, default: int = 50) -> Any:
    return Field(default, ge=1, le=500, description=f"Maximum {what} to return")


def _offset() -> Any:
    return Field(0, ge=0, le=9_000, description="Results to skip: next_offset of the last answer, same arguments")


def _date_range() -> Any:
    return Field(
        "LAST_30_DAYS",
        description="Period of the metrics, in the time zone of the account. The LAST_..._DAYS ones end yesterday",
    )


def _start_date() -> Any:
    return Field(None, description="First day of the metrics, as 2026-01-31, instead of date_range. Needs end_date")


def _end_date() -> Any:
    return Field(None, description="Last day of the metrics, as 2026-01-31")


def _validate_only() -> Any:
    return Field(False, description="Only ask Google whether it would accept this, without changing anything")


def _currency_code(required: bool = False) -> Any:
    about = "Currency the amounts are in, e.g. EUR. It has to be the one of the account: nothing is converted"
    return Field(... if required else None, description=about)


def _statuses() -> Any:
    return Field(None, description="Only those with this status. All but the removed ones if left out")


def _status_is(field: str, status: str | None) -> str:
    return f"{field} = '{status}'" if status else f"{field} != 'REMOVED'"


class _GoogleAdsTool(Tool):
    """Login fields shared by every Google Ads tool."""

    integration: Annotated[str, Integration("google_ads")] | None = None
    token: SecretStr | None = None
    default_customer_id: str | None = None
    login_customer_id: str | None = None

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        fields = ("integration", "token", "default_customer_id", "login_customer_id")
        return {**super().get_config(), **self._annotate_config({name: getattr(self, name) for name in fields})}


class _GoogleAdsBudgetTool(_GoogleAdsTool):
    """A tool that can set a budget."""

    max_daily_budget: float | None = Field(
        None, gt=0, description="Highest daily budget it may set, in the currency of the account"
    )

    def get_config(self) -> dict[str, Any]:
        """See base class."""
        return {**super().get_config(), **self._annotate_config({"max_daily_budget": self.max_daily_budget})}


# ---------------------------------------------------------------------------
# Tools: accounts and free queries
# ---------------------------------------------------------------------------

#: Accounts whose name is looked up, one request each, when listing the ones a login reaches.
_MAX_NAMED = 20
_ACCOUNT_FIELDS = ("customer.id", "customer.descriptive_name", _CURRENCY, "customer.time_zone", "customer.manager")


def _shown_account(row: dict[str, Any], key: str = "customer") -> dict[str, Any]:
    return _known(
        customer_id=str(_dig(row, f"{key}.id")),
        name=_dig(row, f"{key}.descriptiveName"),
        is_manager=bool(_dig(row, f"{key}.manager")),
        currency=_dig(row, f"{key}.currencyCode"),
        time_zone=_dig(row, f"{key}.timeZone"),
        status=_dig(row, f"{key}.status"),
        level=_dig(row, f"{key}.level"),
        is_test=_dig(row, f"{key}.testAccount"),
    )


class GoogleAdsListAccounts(_GoogleAdsTool):
    name: str = "google_ads_list_accounts"
    description: str | None = (
        "List the Google Ads accounts this login reaches by itself, or the accounts under a manager account with "
        "manager_customer_id. An account reached through a manager needs that manager in login_customer_id in the "
        "other tools."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_accounts(
            manager_customer_id: str | None = Field(None, description="List the accounts under this manager account"),
            direct_only: bool = Field(False, description="Only the accounts right under the manager, not further down"),
            max_results: int = _max_results("accounts", 100),
            offset: int = _offset(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            if manager_customer_id:
                login = await _login(self, manager_customer_id, login_customer_id)
                login.manager = login.manager or login.customer
                where = ["customer_client.level <= 1"] if direct_only else []
                fields = ("id", "descriptive_name", "currency_code", "time_zone", "manager", "status", "level")
                return await _listed(
                    login,
                    "accounts",
                    lambda row: _shown_account(row, "customerClient"),
                    select=[*(f"customer_client.{name}" for name in fields), "customer_client.test_account"],
                    source="customer_client",
                    where=where,
                    order="customer_client.level, customer_client.id",
                    max_results=max_results,
                    offset=offset,
                    money=False,
                )

            login = await _login(self, needs_customer=False)
            login.manager = None
            answer = await _send(login, "GET", f"{_API}/customers:listAccessibleCustomers", "the list of accounts")
            found = sorted(str(_tail(name)) for name in answer.get("resourceNames") or [])
            page, more = _page(found, max_results, offset)

            async def described(customer: str) -> dict[str, Any]:
                query = (
                    f"SELECT {', '.join(_ACCOUNT_FIELDS)}, customer.status, customer.test_account FROM customer LIMIT 1"
                )
                try:
                    rows = await _search(_Login(login.token, customer, None), query, f"the account {customer}")
                except GoogleAdsError as exc:
                    # A cancelled account is still listed, but it cannot be read.
                    return {"customer_id": customer, "problem": exc.codes[0] if exc.codes else str(exc)[:200]}
                return _shown_account(rows[0]) if rows else {"customer_id": customer}

            accounts = await asyncio.gather(*(described(customer) for customer in page[:_MAX_NAMED]))
            result: dict[str, Any] = {
                "accounts": [*accounts, *({"customer_id": customer} for customer in page[_MAX_NAMED:])],
                **more,
            }
            if len(page) > _MAX_NAMED:
                result["note"] = f"Only the first {_MAX_NAMED} have their details. google_ads_get_account has the rest."
            return result

        super().__init__(handler=_list_accounts, **kwargs)


class GoogleAdsGetAccount(_GoogleAdsTool):
    name: str = "google_ads_get_account"
    description: str | None = (
        "Get a Google Ads account: name, currency, time zone, status, optimization score and conversion tracking, with "
        "its metrics of a period. A manager account has no metrics."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _get_account(
            date_range: DateRange = _date_range(),
            start_date: str | None = _start_date(),
            end_date: str | None = _end_date(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            period, called = _during(date_range, start_date, end_date)
            login = await _login(self, customer_id, login_customer_id)
            what = f"the account {login.customer}"
            fields = (
                *_ACCOUNT_FIELDS,
                "customer.status",
                "customer.test_account",
                "customer.optimization_score",
                "customer.auto_tagging_enabled",
                "customer.conversion_tracking_setting.conversion_tracking_status",
            )
            rows = await _search(login, f"SELECT {', '.join(fields)} FROM customer LIMIT 1", what)
            if not rows:
                raise GoogleAdsError(f"Google says nothing of {what}.")
            account = _shown_account(rows[0]) | _known(
                optimization_score=_dig(rows[0], "customer.optimizationScore"),
                auto_tagging=_dig(rows[0], "customer.autoTaggingEnabled"),
                conversion_tracking=_dig(rows[0], "customer.conversionTrackingSetting.conversionTrackingStatus"),
            )
            if account["is_manager"]:
                return account
            query = f"SELECT {', '.join(_METRICS)} FROM customer WHERE {period} LIMIT 1"
            metrics = await _search(login, query, what)
            return {**account, "period": called, "metrics": _performance(metrics[0] if metrics else {})}

        super().__init__(handler=_get_account, **kwargs)


class GoogleAdsQuery(_GoogleAdsTool):
    name: str = "google_ads_query"
    description: str | None = (
        "Read anything from a Google Ads account with a query in Google Ads Query Language, e.g. SELECT campaign.name, "
        "metrics.clicks FROM campaign WHERE segments.date DURING LAST_7_DAYS ORDER BY metrics.clicks DESC. It cannot "
        "change anything. Conditions only join with AND. Inside the query amounts are in micros (metrics.cost_micros > "
        "5000000 is over 5); in the answer they already come in the currency of the account, without 'Micros' in the "
        "name. For an average cost ask for metrics.cost_micros and metrics.clicks or metrics.conversions and divide. "
        "google_ads_list_fields shows the fields there are."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _query(
            query: str = Field(..., description="The query: SELECT ... FROM ... [WHERE ...] [ORDER BY ...] [LIMIT n]"),
            max_results: int = Field(100, ge=1, le=1_000, description="Maximum rows to return"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            asked = _parsed(query)
            login = await _login(self, customer_id, login_customer_id)
            read = min(offset + max_results + 1, asked.limit if asked.limit is not None else _PAGE)
            rows = await _search(login, f"{asked.head} LIMIT {read} {asked.parameters}".strip(), "the query")
            page, more = _page(rows, max_results, offset)
            result: dict[str, Any] = {"customer_id": login.customer}
            notes = []
            if _has_micros(page):
                if asked.resource in _OWN_CURRENCY:
                    notes.append("Each amount is in the currency of its row, which may not be the one of the account.")
                else:
                    result["currency"] = await _currency(login)
            if unstated := sorted(set(_UNSTATED_UNIT.findall(asked.head))):
                notes.append(
                    f"{', '.join(unstated)}: as Google sent them. Its documentation does not say their unit, which may "
                    "be micros. For a sure amount divide metrics.cost_micros by the clicks, conversions or impressions."
                )
            if len(rows) == _PAGE == offset + max_results:
                notes.append(f"Only the first {_PAGE:,} rows can be read, and there may be more: narrow the query.")
            if notes:
                result["note"] = " ".join(notes)
            wants_names = "resource_name" in asked.head
            return {**result, "rows": [_in_currency(row if wants_names else _unnamed(row)) for row in page], **more}

        super().__init__(handler=_query, **kwargs)


async def _currency(login: _Login) -> str:
    rows = await _search(login, f"SELECT {_CURRENCY} FROM customer LIMIT 1", f"the account {login.customer}")
    return str(_dig(rows[0], "customer.currencyCode")) if rows else "unknown"


def _unnamed(row: dict[str, Any]) -> dict[str, Any]:
    """A row without the resource names Google adds to each resource, asked for or not."""
    shown = {}
    for name, value in row.items():
        if isinstance(value, dict) and "resourceName" in value:
            value = {inner: content for inner, content in value.items() if inner != "resourceName"}
            if not value:
                continue
        shown[name] = value
    return shown


class GoogleAdsListFields(_GoogleAdsTool):
    name: str = "google_ads_list_fields"
    description: str | None = (
        "Look up what can be used in google_ads_query. With resource, the fields of that resource and the metrics, "
        "segments and other resources that go with it in FROM. With contains, the fields whose name has that text, "
        "with their type and values."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_fields(
            resource: str | None = Field(
                None, description="Resource of FROM, e.g. campaign, keyword_view, asset_group"
            ),
            contains: str | None = Field(None, min_length=2, description="Text in the name of the field, e.g. budget"),
            max_results: int = _max_results("fields", 200),
        ) -> Any:
            if bool(resource) == bool(contains):
                raise ValueError("Pass either resource or contains.")
            login = await _login(self, needs_customer=False)

            async def fields(query: str, size: int) -> list[dict[str, Any]]:
                body = {"query": query, "pageSize": size}
                answer = await _send(login, "POST", f"{_API}/googleAdsFields:search", "the list of fields", body=body)
                return answer.get("results") or []

            described = "SELECT name, category, data_type, selectable, filterable, sortable, is_repeated"
            if contains:
                query = f"{described}, enum_values WHERE name LIKE {_containing(contains.strip().lower())}"
                found = await fields(query, max_results)
                return {
                    "fields": [
                        _known(
                            name=field.get("name"),
                            category=field.get("category"),
                            type=field.get("dataType"),
                            repeated=field.get("isRepeated") or None,
                            filterable=field.get("filterable"),
                            sortable=field.get("sortable"),
                            values=(field.get("enumValues") or [])[:100],
                        )
                        for field in found
                    ]
                }
            called = str(resource).strip().lower()
            if not re.fullmatch(r"[a-z][a-z_]*", called):
                raise ValueError(f"{resource!r} is not the name of a resource. It looks like ad_group.")
            about = await fields(
                f"SELECT name, category, attribute_resources, metrics, segments WHERE name = '{called}'", 1
            )
            if not about or about[0].get("category") != "RESOURCE":
                raise ValueError(f"Google Ads has no resource {called}. Try with contains.")
            own = await fields(f"{described} WHERE name LIKE '{called}.%' AND category = 'ATTRIBUTE'", max_results)
            return {
                "resource": called,
                "fields": {str(field.get("name")): field.get("dataType") for field in own},
                "resources_that_can_be_added": about[0].get("attributeResources") or [],
                "metrics": about[0].get("metrics") or [],
                "segments": about[0].get("segments") or [],
            }

        super().__init__(handler=_list_fields, **kwargs)


# ---------------------------------------------------------------------------
# Tools: reading campaigns and what is in them
# ---------------------------------------------------------------------------


def _shown_bidding(source: Any) -> dict[str, Any]:
    """The limits of a campaign or a portfolio strategy, whichever scheme it uses."""
    return _known(
        target_cpa=_money(source, "maximizeConversions.targetCpaMicros") or _money(source, "targetCpa.targetCpaMicros"),
        target_roas=_dig(source, "maximizeConversionValue.targetRoas") or _dig(source, "targetRoas.targetRoas"),
        max_cpc=_money(source, "targetSpend.cpcBidCeilingMicros")
        or _money(source, "targetImpressionShare.cpcBidCeilingMicros"),
        target_impression_share=_money(source, "targetImpressionShare.locationFractionMicros"),
        target_impression_share_location=_dig(source, "targetImpressionShare.location"),
    )


_BIDDING_FIELDS = (
    "maximize_conversions.target_cpa_micros",
    "maximize_conversion_value.target_roas",
    "target_cpa.target_cpa_micros",
    "target_roas.target_roas",
    "target_spend.cpc_bid_ceiling_micros",
    "target_impression_share.location",
    "target_impression_share.location_fraction_micros",
    "target_impression_share.cpc_bid_ceiling_micros",
)


def _shown_campaign(row: dict[str, Any]) -> dict[str, Any]:
    campaign, budget = row.get("campaign") or {}, row.get("campaignBudget") or {}
    networks = campaign.get("networkSettings") or {}
    return _known(
        campaign_id=campaign.get("id"),
        name=campaign.get("name"),
        status=campaign.get("status"),
        primary_status=campaign.get("primaryStatus"),
        primary_status_reasons=campaign.get("primaryStatusReasons"),
        type=campaign.get("advertisingChannelType"),
        start=campaign.get("startDateTime"),
        end=campaign.get("endDateTime"),
        budget=_known(
            budget_id=budget.get("id"),
            daily_amount=_money(budget, "amountMicros"),
            total_amount=_money(budget, "totalAmountMicros"),
            shared=budget.get("explicitlyShared"),
        ),
        bidding=_known(
            strategy=campaign.get("biddingStrategyType"),
            portfolio_strategy_id=_tail(campaign.get("biddingStrategy")),
            **_shown_bidding(campaign),
        ),
        networks=_known(
            google_search=networks.get("targetGoogleSearch"),
            search_partners=networks.get("targetSearchNetwork"),
            display=networks.get("targetContentNetwork"),
        ),
        optimization_score=campaign.get("optimizationScore"),
        metrics=_performance(row)
        | _known(
            search_impression_share=_dig(row, "metrics.searchImpressionShare"),
            search_lost_to_budget=_dig(row, "metrics.searchBudgetLostImpressionShare"),
            search_lost_to_rank=_dig(row, "metrics.searchRankLostImpressionShare"),
        ),
    )


class GoogleAdsListCampaigns(_GoogleAdsTool):
    name: str = "google_ads_list_campaigns"
    description: str | None = (
        "List the campaigns of a Google Ads account with their status, budget, bidding, networks and metrics of a "
        "period, those that spent most first. For search campaigns it adds the impression share, and how much of it "
        "was lost to the budget and to the rank, as fractions of 1 (Google gives 0.0999 for anything under 0.1 and "
        "0.9001 for anything lost over 0.9)."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_campaigns(
            status: Status | None = _statuses(),
            name_contains: str | None = Field(None, description="Only campaigns with this text in the name"),
            campaign_ids: list[str] | None = Field(None, description="Only these campaigns"),
            channel_type: Literal[
                "SEARCH",
                "PERFORMANCE_MAX",
                "DISPLAY",
                "SHOPPING",
                "VIDEO",
                "DEMAND_GEN",
                "MULTI_CHANNEL",
                "LOCAL_SERVICES",
                "SMART",
                "HOTEL",
                "TRAVEL",
                "LOCAL",
            ]
            | None = Field(None, description="Only campaigns of this type"),
            date_range: DateRange = _date_range(),
            start_date: str | None = _start_date(),
            end_date: str | None = _end_date(),
            max_results: int = _max_results("campaigns"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            period, called = _during(date_range, start_date, end_date)
            login = await _login(self, customer_id, login_customer_id)
            where = [period, _status_is("campaign.status", status)]
            if name_contains:
                where.append(f"campaign.name LIKE {_containing(name_contains)}")
            if campaign_ids:
                where.append(f"campaign.id {_any_of(_id(login, 'campaigns', one) for one in campaign_ids)}")
            if channel_type:
                where.append(f"campaign.advertising_channel_type = '{channel_type}'")
            listed = await _listed(
                login,
                "campaigns",
                _shown_campaign,
                select=(
                    "campaign.id",
                    "campaign.name",
                    "campaign.status",
                    "campaign.primary_status",
                    "campaign.primary_status_reasons",
                    "campaign.advertising_channel_type",
                    "campaign.start_date_time",
                    "campaign.end_date_time",
                    "campaign.bidding_strategy_type",
                    "campaign.bidding_strategy",
                    *(f"campaign.{field}" for field in _BIDDING_FIELDS),
                    "campaign.network_settings.target_google_search",
                    "campaign.network_settings.target_search_network",
                    "campaign.network_settings.target_content_network",
                    "campaign.optimization_score",
                    "campaign_budget.id",
                    "campaign_budget.amount_micros",
                    "campaign_budget.total_amount_micros",
                    "campaign_budget.explicitly_shared",
                    *_METRICS,
                    "metrics.search_impression_share",
                    "metrics.search_budget_lost_impression_share",
                    "metrics.search_rank_lost_impression_share",
                ),
                source="campaign",
                where=where,
                order="metrics.cost_micros DESC, campaign.id",
                max_results=max_results,
                offset=offset,
            )
            return {"period": called, **listed}

        super().__init__(handler=_list_campaigns, **kwargs)


class GoogleAdsListBudgets(_GoogleAdsTool):
    name: str = "google_ads_list_budgets"
    description: str | None = (
        "List the budgets of a Google Ads account: daily amount, how many campaigns share each one, what they spent a "
        "day on average and as a share of it (spent_share over 1 is over budget), and the amount Google recommends if "
        "they are limited. A day may cost more than the daily amount: what Google caps is the month, at 30.4 times it."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_budgets(
            days: Literal[7, 14, 30] = Field(30, description="Days the average spend is taken over, up to yesterday"),
            max_results: int = _max_results("budgets"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            login = await _login(self, customer_id, login_customer_id)

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                budget = row.get("campaignBudget") or {}
                daily, spent = _money(budget, "amountMicros"), (_money(row, "metrics.costMicros") or 0.0) / days
                return _known(
                    budget_id=budget.get("id"),
                    name=budget.get("name"),
                    daily_amount=daily,
                    total_amount=_money(budget, "totalAmountMicros"),
                    period=budget.get("period"),
                    shared=budget.get("explicitlyShared"),
                    campaigns_using_it=int(budget.get("referenceCount") or 0),
                    average_daily_cost=round(spent, 2),
                    spent_share=round(spent / daily, 4) if daily else None,
                    recommended_amount=_money(budget, "recommendedBudgetAmountMicros")
                    if budget.get("hasRecommendedBudget")
                    else None,
                )

            listed = await _listed(
                login,
                "budgets",
                shown,
                select=(
                    "campaign_budget.id",
                    "campaign_budget.name",
                    "campaign_budget.amount_micros",
                    "campaign_budget.total_amount_micros",
                    "campaign_budget.period",
                    "campaign_budget.explicitly_shared",
                    "campaign_budget.reference_count",
                    "campaign_budget.has_recommended_budget",
                    "campaign_budget.recommended_budget_amount_micros",
                    "metrics.cost_micros",
                ),
                source="campaign_budget",
                where=(f"segments.date DURING LAST_{days}_DAYS", "campaign_budget.status != 'REMOVED'"),
                order="metrics.cost_micros DESC, campaign_budget.id",
                max_results=max_results,
                offset=offset,
            )
            return {"period": f"LAST_{days}_DAYS", **listed}

        super().__init__(handler=_list_budgets, **kwargs)


class GoogleAdsListBiddingStrategies(_GoogleAdsTool):
    name: str = "google_ads_list_bidding_strategies"
    description: str | None = (
        "List the portfolio bidding strategies of a Google Ads account, the ones several campaigns share, with their "
        "targets, how many campaigns use them and their metrics of a period."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_bidding_strategies(
            date_range: DateRange = _date_range(),
            start_date: str | None = _start_date(),
            end_date: str | None = _end_date(),
            max_results: int = _max_results("strategies"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            period, called = _during(date_range, start_date, end_date)
            login = await _login(self, customer_id, login_customer_id)

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                strategy = row.get("biddingStrategy") or {}
                return _known(
                    strategy_id=strategy.get("id"),
                    name=strategy.get("name"),
                    type=strategy.get("type"),
                    status=strategy.get("status"),
                    # The targets are in this one. The metrics are in the currency of the account.
                    targets_currency=strategy.get("effectiveCurrencyCode"),
                    **_shown_bidding(strategy),
                    campaigns_using_it=int(strategy.get("nonRemovedCampaignCount") or 0),
                    metrics=_performance(row),
                )

            names = ("id", "name", "type", "status", "effective_currency_code", "non_removed_campaign_count")
            listed = await _listed(
                login,
                "bidding_strategies",
                shown,
                select=[*(f"bidding_strategy.{name}" for name in (*names, *_BIDDING_FIELDS)), *_METRICS],
                source="bidding_strategy",
                where=(period, "bidding_strategy.status != 'REMOVED'"),
                order="metrics.cost_micros DESC, bidding_strategy.id",
                max_results=max_results,
                offset=offset,
            )
            return {"period": called, **listed}

        super().__init__(handler=_list_bidding_strategies, **kwargs)


def _parents(login: _Login, campaign_id: str | None, ad_group_id: str | None = None) -> list[str]:
    where = []
    if campaign_id:
        where.append(f"campaign.id = {_id(login, 'campaigns', campaign_id)}")
    if ad_group_id:
        where.append(f"ad_group.id = {_id(login, 'adGroups', ad_group_id)}")
    return where


def _shown_parents(row: dict[str, Any]) -> dict[str, Any]:
    return _known(
        campaign_id=_dig(row, "campaign.id"),
        campaign=_dig(row, "campaign.name"),
        ad_group_id=_dig(row, "adGroup.id"),
        ad_group=_dig(row, "adGroup.name"),
    )


_PARENTS = ("campaign.id", "campaign.name", "ad_group.id", "ad_group.name")


class GoogleAdsListAdGroups(_GoogleAdsTool):
    name: str = "google_ads_list_ad_groups"
    description: str | None = (
        "List the ad groups of a Google Ads account or campaign with their status, bids and metrics of a period, those "
        "that spent most first."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_ad_groups(
            campaign_id: str | None = Field(None, description="Only the ad groups of this campaign"),
            status: Status | None = _statuses(),
            name_contains: str | None = Field(None, description="Only ad groups with this text in the name"),
            date_range: DateRange = _date_range(),
            start_date: str | None = _start_date(),
            end_date: str | None = _end_date(),
            max_results: int = _max_results("ad groups"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            period, called = _during(date_range, start_date, end_date)
            login = await _login(self, customer_id, login_customer_id)
            where = [period, _status_is("ad_group.status", status), *_parents(login, campaign_id)]
            if name_contains:
                where.append(f"ad_group.name LIKE {_containing(name_contains)}")

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                group = row.get("adGroup") or {}
                return _shown_parents(row) | _known(
                    status=group.get("status"),
                    campaign_status=_dig(row, "campaign.status"),
                    type=group.get("type"),
                    cpc_bid=_money(group, "cpcBidMicros"),
                    target_cpa=_money(group, "targetCpaMicros"),
                    target_roas=group.get("targetRoas"),
                    metrics=_performance(row),
                )

            listed = await _listed(
                login,
                "ad_groups",
                shown,
                select=(
                    *_PARENTS,
                    "campaign.status",
                    "ad_group.status",
                    "ad_group.type",
                    "ad_group.cpc_bid_micros",
                    "ad_group.target_cpa_micros",
                    "ad_group.target_roas",
                    *_METRICS,
                ),
                source="ad_group",
                where=where,
                order="metrics.cost_micros DESC, ad_group.id",
                max_results=max_results,
                offset=offset,
            )
            return {"period": called, **listed}

        super().__init__(handler=_list_ad_groups, **kwargs)


def _pinned(asset: dict[str, Any]) -> str | None:
    place = asset.get("pinnedField")
    return place if place not in ("UNSPECIFIED", "UNKNOWN") else None


def _shown_texts(assets: Any) -> list[dict[str, Any]]:
    return [_known(text=asset.get("text"), pinned=_pinned(asset)) for asset in assets or []]


_AD_TEXTS = tuple(
    f"ad_group_ad.ad.responsive_search_ad.{name}" for name in ("headlines", "descriptions", "path1", "path2")
)


class GoogleAdsListAds(_GoogleAdsTool):
    name: str = "google_ads_list_ads"
    description: str | None = (
        "List the ads of a Google Ads account, campaign or ad group with their texts, strength, policy review and "
        "metrics of a period, those that spent most first. Performance Max campaigns have asset groups instead."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_ads(
            campaign_id: str | None = Field(None, description="Only the ads of this campaign"),
            ad_group_id: str | None = Field(None, description="Only the ads of this ad group"),
            status: Status | None = _statuses(),
            disapproved_only: bool = Field(
                False, description="Only ads Google disapproved or limited for its policies"
            ),
            date_range: DateRange = _date_range(),
            start_date: str | None = _start_date(),
            end_date: str | None = _end_date(),
            max_results: int = _max_results("ads"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            period, called = _during(date_range, start_date, end_date)
            login = await _login(self, customer_id, login_customer_id)
            where = [period, _status_is("ad_group_ad.status", status), *_parents(login, campaign_id, ad_group_id)]
            if disapproved_only:
                refused = _any_of(("'DISAPPROVED'", "'AREA_OF_INTEREST_ONLY'", "'APPROVED_LIMITED'"))
                where.append(f"ad_group_ad.policy_summary.approval_status {refused}")

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                ad = _dig(row, "adGroupAd.ad") or {}
                texts, policy = ad.get("responsiveSearchAd") or {}, _dig(row, "adGroupAd.policySummary") or {}
                return {
                    "ad_id": f"{_dig(row, 'adGroup.id')}~{ad.get('id')}",
                    **_shown_parents(row),
                    **_known(
                        status=_dig(row, "adGroupAd.status"),
                        type=ad.get("type"),
                        final_urls=ad.get("finalUrls"),
                        headlines=_shown_texts(texts.get("headlines")),
                        descriptions=_shown_texts(texts.get("descriptions")),
                        path1=texts.get("path1"),
                        path2=texts.get("path2"),
                        strength=_dig(row, "adGroupAd.adStrength"),
                        approval=policy.get("approvalStatus"),
                        review=policy.get("reviewStatus"),
                        policy_topics=[entry.get("topic") for entry in policy.get("policyTopicEntries") or []],
                        metrics=_performance(row),
                    ),
                }

            listed = await _listed(
                login,
                "ads",
                shown,
                select=(
                    *_PARENTS,
                    "ad_group_ad.status",
                    "ad_group_ad.ad.id",
                    "ad_group_ad.ad.type",
                    "ad_group_ad.ad.final_urls",
                    *_AD_TEXTS,
                    "ad_group_ad.ad_strength",
                    "ad_group_ad.policy_summary.approval_status",
                    "ad_group_ad.policy_summary.review_status",
                    "ad_group_ad.policy_summary.policy_topic_entries",
                    *_METRICS,
                ),
                source="ad_group_ad",
                where=where,
                order="metrics.cost_micros DESC, ad_group_ad.ad.id",
                max_results=max_results,
                offset=offset,
            )
            return {"period": called, **listed}

        super().__init__(handler=_list_ads, **kwargs)


def _spent_over(login_currency_amount: float | None, without_conversions: bool) -> list[str]:
    where = []
    if login_currency_amount is not None:
        where.append(f"metrics.cost_micros >= {_micros(login_currency_amount, 'min_cost')}")
    if without_conversions:
        where.append("metrics.conversions = 0")
    return where


def _min_cost() -> Any:
    return Field(None, gt=0, description="Only those that cost at least this in the period, in the account's currency")


def _without_conversions() -> Any:
    return Field(False, description="Only those with no conversions in the period")


class GoogleAdsListKeywords(_GoogleAdsTool):
    name: str = "google_ads_list_keywords"
    description: str | None = (
        "List the keywords of a Google Ads account, campaign or ad group with their match type, bid, quality score (1 "
        "to 10) and metrics of a period, those that cost most first. Google leaves out of the metrics the keywords "
        "that were not shown in the period: with_metrics false lists every keyword, without metrics. Negative keywords "
        "are in google_ads_list_negative_keywords."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_keywords(
            campaign_id: str | None = Field(None, description="Only the keywords of this campaign"),
            ad_group_id: str | None = Field(None, description="Only the keywords of this ad group"),
            status: Status | None = _statuses(),
            text_contains: str | None = Field(None, description="Only keywords with this text"),
            max_quality_score: int | None = Field(
                None, ge=1, le=10, description="Only keywords with this quality score or a lower one"
            ),
            min_cost: float | None = _min_cost(),
            without_conversions: bool = _without_conversions(),
            with_metrics: bool = Field(True, description="False to list every keyword, shown in the period or not"),
            date_range: DateRange = _date_range(),
            start_date: str | None = _start_date(),
            end_date: str | None = _end_date(),
            max_results: int = _max_results("keywords"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            period, called = _during(date_range, start_date, end_date)
            costs = _spent_over(min_cost, without_conversions)
            if costs and not with_metrics:
                raise ValueError("min_cost and without_conversions need with_metrics.")
            login = await _login(self, customer_id, login_customer_id)
            where = [_status_is("ad_group_criterion.status", status), *_parents(login, campaign_id, ad_group_id)]
            if text_contains:
                where.append(f"ad_group_criterion.keyword.text LIKE {_containing(text_contains)}")
            if max_quality_score:
                where.append(f"ad_group_criterion.quality_info.quality_score <= {max_quality_score}")
            if with_metrics:
                where = [period, *where, *costs]
            else:
                where += ["ad_group_criterion.type = 'KEYWORD'", "ad_group_criterion.negative = FALSE"]

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                keyword = row.get("adGroupCriterion") or {}
                quality = keyword.get("qualityInfo") or {}
                return {
                    "keyword_id": f"{_dig(row, 'adGroup.id')}~{keyword.get('criterionId')}",
                    "text": _dig(keyword, "keyword.text"),
                    "match_type": _dig(keyword, "keyword.matchType"),
                    **_shown_parents(row),
                    **_known(
                        status=keyword.get("status"),
                        serving_status=keyword.get("systemServingStatus"),
                        approval=keyword.get("approvalStatus"),
                        cpc_bid=_money(keyword, "effectiveCpcBidMicros"),
                        has_own_bid=keyword.get("cpcBidMicros") is not None,
                        quality_score=quality.get("qualityScore"),
                        ad_relevance=quality.get("creativeQualityScore"),
                        landing_page=quality.get("postClickQualityScore"),
                        expected_ctr=quality.get("searchPredictedCtr"),
                        metrics=_performance(row) if with_metrics else None,
                    ),
                }

            listed = await _listed(
                login,
                "keywords",
                shown,
                select=(
                    *_PARENTS,
                    "ad_group_criterion.criterion_id",
                    "ad_group_criterion.keyword.text",
                    "ad_group_criterion.keyword.match_type",
                    "ad_group_criterion.status",
                    "ad_group_criterion.system_serving_status",
                    "ad_group_criterion.approval_status",
                    "ad_group_criterion.cpc_bid_micros",
                    "ad_group_criterion.effective_cpc_bid_micros",
                    "ad_group_criterion.quality_info.quality_score",
                    "ad_group_criterion.quality_info.creative_quality_score",
                    "ad_group_criterion.quality_info.post_click_quality_score",
                    "ad_group_criterion.quality_info.search_predicted_ctr",
                    *(_METRICS if with_metrics else ()),
                ),
                source="keyword_view" if with_metrics else "ad_group_criterion",
                where=where,
                order=("metrics.cost_micros DESC, " if with_metrics else "")
                + "ad_group.id, ad_group_criterion.criterion_id",
                max_results=max_results,
                offset=offset,
            )
            return {**({"period": called} if with_metrics else {}), **listed}

        super().__init__(handler=_list_keywords, **kwargs)


class GoogleAdsListNegativeKeywords(_GoogleAdsTool):
    name: str = "google_ads_list_negative_keywords"
    description: str | None = (
        "List the negative keywords of a Google Ads account, the ones that stop ads from showing: those of campaigns, "
        "those of ad groups or those in shared lists, the one of the whole account included."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_negative_keywords(
            level: Literal["campaign", "ad_group", "shared_list"] = Field("campaign", description="Where they are set"),
            campaign_id: str | None = Field(None, description="Only those of this campaign. Not for shared lists"),
            ad_group_id: str | None = Field(None, description="Only those of this ad group, with level ad_group"),
            list_id: str | None = Field(None, description="Only those in this shared list, with level shared_list"),
            text_contains: str | None = Field(None, description="Only negative keywords with this text"),
            max_results: int = _max_results("negative keywords", 100),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            misplaced = (level == "shared_list" and campaign_id) or (level != "shared_list" and list_id)
            if misplaced or (level != "ad_group" and ad_group_id):
                raise ValueError(f"That filter does not go with level {level}.")
            login = await _login(self, customer_id, login_customer_id)
            source, key, parents = {
                "campaign": ("campaign_criterion", "campaignCriterion", _PARENTS[:2]),
                "ad_group": ("ad_group_criterion", "adGroupCriterion", _PARENTS),
                "shared_list": ("shared_criterion", "sharedCriterion", ("shared_set.id", "shared_set.name")),
            }[level]
            owner = {"campaign": "campaign.id", "ad_group": "adGroup.id", "shared_list": "sharedSet.id"}[level]
            where = [f"{source}.type = 'KEYWORD'", *_parents(login, campaign_id, ad_group_id)]
            if level == "shared_list":
                where.append("shared_set.type IN ('NEGATIVE_KEYWORDS', 'ACCOUNT_LEVEL_NEGATIVE_KEYWORDS')")
                where += [f"shared_set.id = {_id(login, 'sharedSets', list_id)}"] if list_id else []
            else:
                where += [f"{source}.negative = TRUE", f"{source}.status != 'REMOVED'"]
            if text_contains:
                where.append(f"{source}.keyword.text LIKE {_containing(text_contains)}")

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                return {
                    "negative_keyword_id": f"{_dig(row, owner)}~{_dig(row, f'{key}.criterionId')}",
                    "text": _dig(row, f"{key}.keyword.text"),
                    "match_type": _dig(row, f"{key}.keyword.matchType"),
                    **_shown_parents(row),
                    **_known(list_id=_dig(row, "sharedSet.id"), list=_dig(row, "sharedSet.name")),
                }

            listed = await _listed(
                login,
                "negative_keywords",
                shown,
                select=(
                    *parents,
                    f"{source}.criterion_id",
                    f"{source}.keyword.text",
                    f"{source}.keyword.match_type",
                ),
                source=source,
                where=where,
                order=f"{parents[-2]}, {source}.criterion_id",
                max_results=max_results,
                offset=offset,
                money=False,
            )
            return {"level": level, **listed}

        super().__init__(handler=_list_negative_keywords, **kwargs)


class GoogleAdsListSearchTerms(_GoogleAdsTool):
    name: str = "google_ads_list_search_terms"
    description: str | None = (
        "List what people searched for when the ads showed, with the metrics of a period, the most expensive first. "
        "Use it to find new keywords, or searches to exclude: min_cost with without_conversions. By ad group it says "
        "whether each one is already a keyword (ADDED) or excluded (EXCLUDED); by campaign it includes Performance Max."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_search_terms(
            level: Literal["ad_group", "campaign"] = Field(
                "ad_group", description="One row per search and ad group, or per search and campaign"
            ),
            campaign_id: str | None = Field(None, description="Only searches that showed ads of this campaign"),
            ad_group_id: str | None = Field(None, description="Only those of this ad group, with level ad_group"),
            text_contains: str | None = Field(None, description="Only searches with this text"),
            status: Literal["ADDED", "EXCLUDED", "ADDED_EXCLUDED", "NONE"] | None = Field(
                None, description="Only those with this status, with level ad_group. NONE are neither"
            ),
            min_cost: float | None = _min_cost(),
            without_conversions: bool = _without_conversions(),
            date_range: DateRange = _date_range(),
            start_date: str | None = _start_date(),
            end_date: str | None = _end_date(),
            max_results: int = _max_results("searches"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            if level == "campaign" and (ad_group_id or status):
                raise ValueError("ad_group_id and status only go with level ad_group.")
            period, called = _during(date_range, start_date, end_date)
            costs = _spent_over(min_cost, without_conversions)
            login = await _login(self, customer_id, login_customer_id)
            by_group = level == "ad_group"
            source, key = (
                ("search_term_view", "searchTermView")
                if by_group
                else ("campaign_search_term_view", "campaignSearchTermView")
            )
            where = [period, *_parents(login, campaign_id, ad_group_id), *costs]
            if text_contains:
                where.append(f"{source}.search_term LIKE {_containing(text_contains)}")
            if status:
                where.append(f"{source}.status = '{status}'")

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                return {
                    "search_term": _dig(row, f"{key}.searchTerm"),
                    **_known(status=_dig(row, f"{key}.status")),
                    **_shown_parents(row),
                    "metrics": _performance(row),
                }

            listed = await _listed(
                login,
                "search_terms",
                shown,
                select=(
                    f"{source}.search_term",
                    *((f"{source}.status", *_PARENTS) if by_group else _PARENTS[:2]),
                    *_METRICS,
                ),
                source=source,
                where=where,
                order=f"metrics.cost_micros DESC, {source}.search_term",
                max_results=max_results,
                offset=offset,
            )
            return {"period": called, **listed}

        super().__init__(handler=_list_search_terms, **kwargs)


class GoogleAdsListAssetGroups(_GoogleAdsTool):
    name: str = "google_ads_list_asset_groups"
    description: str | None = (
        "List the asset groups of the Performance Max campaigns of a Google Ads account, with their status, strength, "
        "addresses and metrics of a period, those that spent most first."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_asset_groups(
            campaign_id: str | None = Field(None, description="Only the asset groups of this campaign"),
            status: Status | None = _statuses(),
            date_range: DateRange = _date_range(),
            start_date: str | None = _start_date(),
            end_date: str | None = _end_date(),
            max_results: int = _max_results("asset groups"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            period, called = _during(date_range, start_date, end_date)
            login = await _login(self, customer_id, login_customer_id)

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                group = row.get("assetGroup") or {}
                return _known(
                    asset_group_id=group.get("id"),
                    name=group.get("name"),
                    **_shown_parents(row),
                    status=group.get("status"),
                    primary_status=group.get("primaryStatus"),
                    primary_status_reasons=group.get("primaryStatusReasons"),
                    strength=group.get("adStrength"),
                    final_urls=group.get("finalUrls"),
                    metrics=_performance(row),
                )

            names = ("id", "name", "status", "primary_status", "primary_status_reasons", "ad_strength", "final_urls")
            listed = await _listed(
                login,
                "asset_groups",
                shown,
                select=[*_PARENTS[:2], *(f"asset_group.{name}" for name in names), *_METRICS],
                source="asset_group",
                where=[period, _status_is("asset_group.status", status), *_parents(login, campaign_id)],
                order="metrics.cost_micros DESC, asset_group.id",
                max_results=max_results,
                offset=offset,
            )
            return {"period": called, **listed}

        super().__init__(handler=_list_asset_groups, **kwargs)


class GoogleAdsListConversionActions(_GoogleAdsTool):
    name: str = "google_ads_list_conversion_actions"
    description: str | None = (
        "List the conversion actions of a Google Ads account: what it counts as a conversion, with its value and how "
        "many there were in a period. takes_uploads says which ones google_ads_upload_conversions can send to."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_conversion_actions(
            uploads_only: bool = Field(False, description="Only those that take uploaded conversions"),
            date_range: DateRange = _date_range(),
            start_date: str | None = _start_date(),
            end_date: str | None = _end_date(),
            max_results: int = _max_results("conversion actions"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            period, called = _during(date_range, start_date, end_date)
            login = await _login(self, customer_id, login_customer_id)
            where = [period, "conversion_action.status != 'REMOVED'"]
            if uploads_only:
                where.append("conversion_action.type = 'UPLOAD_CLICKS'")

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                action = row.get("conversionAction") or {}
                value = action.get("valueSettings") or {}
                return _known(
                    conversion_action_id=action.get("id"),
                    name=action.get("name"),
                    status=action.get("status"),
                    type=action.get("type"),
                    takes_uploads=action.get("type") == "UPLOAD_CLICKS",
                    category=action.get("category"),
                    counting=action.get("countingType"),
                    primary=action.get("primaryForGoal"),
                    default_value=value.get("defaultValue"),
                    default_value_currency=value.get("defaultCurrencyCode"),
                    always_uses_default_value=value.get("alwaysUseDefaultValue"),
                    click_window_days=_whole(action.get("clickThroughLookbackWindowDays")),
                    owner_customer_id=_tail(action.get("ownerCustomer")),
                    conversions=round(float(_dig(row, "metrics.allConversions") or 0), 4),
                    conversions_value=round(float(_dig(row, "metrics.allConversionsValue") or 0), 4),
                )

            names = ("id", "name", "status", "type", "category", "counting_type", "primary_for_goal", "owner_customer")
            listed = await _listed(
                login,
                "conversion_actions",
                shown,
                select=[
                    *(f"conversion_action.{name}" for name in names),
                    "conversion_action.value_settings.default_value",
                    "conversion_action.value_settings.default_currency_code",
                    "conversion_action.value_settings.always_use_default_value",
                    "conversion_action.click_through_lookback_window_days",
                    "metrics.all_conversions",
                    "metrics.all_conversions_value",
                ],
                source="conversion_action",
                where=where,
                order="conversion_action.id",
                max_results=max_results,
                offset=offset,
            )
            return {"period": called, **listed}

        super().__init__(handler=_list_conversion_actions, **kwargs)


class GoogleAdsListAudiences(_GoogleAdsTool):
    name: str = "google_ads_list_audiences"
    description: str | None = (
        "List the audience segments of a Google Ads account (website visitors, customer lists and so on): size, "
        "whether they can be used in search and display, and how long people stay in them. It does not show who is in "
        "them: Google does not say."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_audiences(
            name_contains: str | None = Field(None, description="Only audiences with this text in the name"),
            open_only: bool = Field(False, description="Only those still taking new people"),
            max_results: int = _max_results("audiences"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            login = await _login(self, customer_id, login_customer_id)
            where = []
            if name_contains:
                where.append(f"user_list.name LIKE {_containing(name_contains)}")
            if open_only:
                where.append("user_list.membership_status = 'OPEN'")

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                audience = row.get("userList") or {}
                return _known(
                    audience_id=audience.get("id"),
                    name=audience.get("name"),
                    description=audience.get("description"),
                    type=audience.get("type"),
                    membership=audience.get("membershipStatus"),
                    days_in_it=_whole(audience.get("membershipLifeSpan")),
                    size_for_search=_whole(audience.get("sizeForSearch")),
                    size_for_display=_whole(audience.get("sizeForDisplay")),
                    usable_in_search=audience.get("eligibleForSearch"),
                    usable_in_display=audience.get("eligibleForDisplay"),
                    match_rate=audience.get("matchRatePercentage"),
                    access=audience.get("accessReason"),
                )

            names = (
                "id",
                "name",
                "description",
                "type",
                "membership_status",
                "membership_life_span",
                "size_for_search",
                "size_for_display",
                "eligible_for_search",
                "eligible_for_display",
                "match_rate_percentage",
                "access_reason",
            )
            return await _listed(
                login,
                "audiences",
                shown,
                select=[f"user_list.{name}" for name in names],
                source="user_list",
                where=where,
                order="user_list.id",
                max_results=max_results,
                offset=offset,
                money=False,
            )

        super().__init__(handler=_list_audiences, **kwargs)


class GoogleAdsListChanges(_GoogleAdsTool):
    name: str = "google_ads_list_changes"
    description: str | None = (
        "List what changed in a Google Ads account in the last days, the latest first: when, on what, the old and new "
        "values, and whether it was done on the website, the API or by an automatic rule. Google keeps 30 days, and a "
        "change takes up to 3 minutes to appear."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_changes(
            days: int = Field(7, ge=1, le=29, description="Days to go back from today. Today is always included"),
            campaign_id: str | None = Field(None, description="Only changes to this campaign and what is in it"),
            changed: Literal[
                "CAMPAIGN",
                "CAMPAIGN_BUDGET",
                "CAMPAIGN_CRITERION",
                "AD_GROUP",
                "AD_GROUP_AD",
                "AD_GROUP_CRITERION",
                "AD",
                "ASSET",
            ]
            | None = Field(None, description="Only changes to this. Keywords are criteria"),
            include_user_emails: bool = Field(False, description="Add the email of the person who made each change"),
            max_results: int = _max_results("changes"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            login = await _login(self, customer_id, login_customer_id)
            # The ranges with a name end yesterday. Up to tomorrow, because today may already be another day there.
            today = datetime.now(UTC).date()
            since, until = today - timedelta(days=days), today + timedelta(days=1)
            where = [f"change_event.change_date_time >= '{since}'", f"change_event.change_date_time <= '{until}'"]
            if campaign_id:
                where.append(f"change_event.campaign = '{_name(login, 'campaigns', campaign_id)}'")
            if changed:
                where.append(f"change_event.change_resource_type = '{changed}'")

            def shown(row: dict[str, Any]) -> dict[str, Any]:
                event = row.get("changeEvent") or {}
                return _known(
                    when=event.get("changeDateTime"),
                    operation=event.get("resourceChangeOperation"),
                    changed=event.get("changeResourceType"),
                    resource=event.get("changeResourceName"),
                    campaign_id=_tail(event.get("campaign")),
                    ad_group_id=_tail(event.get("adGroup")),
                    fields=event.get("changedFields"),
                    old=_in_currency(next(iter((event.get("oldResource") or {}).values()), None)),
                    new=_in_currency(next(iter((event.get("newResource") or {}).values()), None)),
                    made_through=event.get("clientType"),
                    user_email=event.get("userEmail"),
                )

            names = [
                "change_date_time",
                "resource_change_operation",
                "change_resource_type",
                "change_resource_name",
                "campaign",
                "ad_group",
                "changed_fields",
                "old_resource",
                "new_resource",
                "client_type",
                *(["user_email"] if include_user_emails else []),
            ]
            listed = await _listed(
                login,
                "changes",
                shown,
                select=[f"change_event.{name}" for name in names],
                source="change_event",
                where=where,
                order="change_event.change_date_time DESC",
                max_results=max_results,
                offset=offset,
            )
            return {"since": str(since), **listed}

        super().__init__(handler=_list_changes, **kwargs)


# ---------------------------------------------------------------------------
# Tools: recommendations, keyword ideas and locations
# ---------------------------------------------------------------------------

#: Recommendations that say what they would set. The rest are listed with their type and expected effect.
_RECOMMENDED_BUDGETS = (
    "campaign_budget_recommendation",
    "forecasting_campaign_budget_recommendation",
    "marginal_roi_campaign_budget_recommendation",
    "move_unused_budget_recommendation",
    "raise_budget_performance_too_low_recommendation",
)
_RECOMMENDED = (
    *_RECOMMENDED_BUDGETS,
    "keyword_recommendation",
    "responsive_search_ad_recommendation",
    "sitelink_asset_recommendation",
    "callout_asset_recommendation",
    "target_cpa_opt_in_recommendation",
    "target_roas_opt_in_recommendation",
    "raise_target_cpa_recommendation",
    "lower_target_roas_recommendation",
    "use_broad_match_keyword_recommendation",
)


def _recommendation(login: _Login, value: str) -> str:
    match = _RECOMMENDATION.fullmatch(value.strip())
    if not match or (match.group(1) and match.group(1) != login.customer):
        raise ValueError(
            f"{value!r} is not a recommendation of this account. google_ads_list_recommendations has them."
        )
    return f"{login.account}/recommendations/{match.group(2)}"


def _shown_recommendation(row: dict[str, Any]) -> dict[str, Any]:
    advice = row.get("recommendation") or {}
    impact = advice.get("impact") or {}
    details = next((value for name, value in advice.items() if name.endswith("Recommendation") and value), None)
    return _known(
        recommendation_id=_tail(advice.get("resourceName")),
        type=advice.get("type"),
        campaign_ids=[_tail(name) for name in advice.get("campaigns") or []] or None,
        campaign_id=_tail(advice.get("campaign")),
        ad_group_id=_tail(advice.get("adGroup")),
        budget_id=_tail(advice.get("campaignBudget")),
        would_set=_in_currency(details),
        now=_in_currency(impact.get("baseMetrics")),
        expected=_in_currency(impact.get("potentialMetrics")),
    )


class GoogleAdsListRecommendations(_GoogleAdsTool):
    name: str = "google_ads_list_recommendations"
    description: str | None = (
        "List what Google recommends changing in a Google Ads account, with what each recommendation would set and its "
        "estimated effect (now against expected, metrics of a week). They are Google's suggestions, and many of them "
        "raise the spend."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _list_recommendations(
            types: list[str] | None = Field(
                None,
                description="Only these types, e.g. CAMPAIGN_BUDGET, KEYWORD, RESPONSIVE_SEARCH_AD, SITELINK_ASSET",
            ),
            campaign_id: str | None = Field(None, description="Only recommendations for this campaign"),
            max_results: int = _max_results("recommendations"),
            offset: int = _offset(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            login = await _login(self, customer_id, login_customer_id)
            where = ["recommendation.dismissed = FALSE"]
            if types:
                where.append(f"recommendation.type {_any_of(_quoted(one.strip().upper()) for one in types)}")
            if campaign_id:
                where.append(f"recommendation.campaign = '{_name(login, 'campaigns', campaign_id)}'")
            names = ("resource_name", "type", "campaign", "campaigns", "ad_group", "campaign_budget", "impact")
            return await _listed(
                login,
                "recommendations",
                _shown_recommendation,
                select=[f"recommendation.{name}" for name in (*names, *_RECOMMENDED)],
                source="recommendation",
                where=where,
                order="recommendation.type",
                max_results=max_results,
                offset=offset,
            )

        super().__init__(handler=_list_recommendations, **kwargs)


class GoogleAdsGetKeywordIdeas(_GoogleAdsTool):
    name: str = "google_ads_get_keyword_ideas"
    description: str | None = (
        "Get keyword ideas from Google's Keyword Planner out of some words, a page or a whole site: monthly searches, "
        "competition and the range of bids for the top of the page, in the currency of the account."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _get_keyword_ideas(
            keywords: list[str] | None = Field(None, max_length=20, description="Words or phrases to start from"),
            url: str | None = Field(None, description="Page to take ideas from, alone or with keywords"),
            whole_site: bool = Field(False, description="Take ideas from the whole site of url. Not with keywords"),
            location_ids: list[str] | None = Field(
                None,
                max_length=10,
                description="Where people search from: IDs of google_ads_search_locations. Everywhere if left out",
            ),
            language_code: str | None = Field(None, description="Language of the searches, e.g. es. All if left out"),
            include_search_partners: bool = Field(False, description="Count searches in Google's partner sites too"),
            max_results: int = _max_results("ideas"),
            page_token: str | None = Field(None, description="next_page_token of the last answer, same arguments"),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            words = [word.strip() for word in keywords or [] if word.strip()]
            if not words and not url:
                raise ValueError("Pass keywords, url or both.")
            if whole_site and (words or not url):
                raise ValueError("whole_site goes with url, and without keywords.")
            login = await _login(self, customer_id, login_customer_id)
            body: dict[str, Any] = {
                "keywordPlanNetwork": "GOOGLE_SEARCH_AND_PARTNERS" if include_search_partners else "GOOGLE_SEARCH",
                "includeAdultKeywords": False,
                "pageSize": max_results,
            }
            if whole_site:
                body["siteSeed"] = {"site": url}
            elif words and url:
                body["keywordAndUrlSeed"] = {"url": url, "keywords": words}
            elif url:
                body["urlSeed"] = {"url": url}
            else:
                body["keywordSeed"] = {"keywords": words}
            if location_ids:
                body["geoTargetConstants"] = [
                    f"geoTargetConstants/{_id(login, 'geoTargetConstants', one)}" for one in location_ids
                ]
            if page_token:
                body["pageToken"] = page_token
            if language_code:
                body["language"] = await _language(login, language_code)
            currency = await _currency(login)
            address = f"{_API}/{login.account}:generateKeywordIdeas"
            answer = await _send(login, "POST", address, "keyword ideas", body=body)

            def shown(idea: dict[str, Any]) -> dict[str, Any]:
                metrics = idea.get("keywordIdeaMetrics") or {}
                return _known(
                    text=idea.get("text"),
                    monthly_searches=_whole(metrics.get("avgMonthlySearches")),
                    competition=metrics.get("competition"),
                    competition_index=_whole(metrics.get("competitionIndex")),
                    low_top_of_page_bid=_money(metrics, "lowTopOfPageBidMicros"),
                    high_top_of_page_bid=_money(metrics, "highTopOfPageBidMicros"),
                )

            ideas = [shown(idea) for idea in answer.get("results") or []]
            more = _known(next_page_token=answer.get("nextPageToken"))
            return {"customer_id": login.customer, "currency": currency, "ideas": ideas, **more}

        super().__init__(handler=_get_keyword_ideas, **kwargs)


async def _language(login: _Login, code: str) -> str:
    query = (
        "SELECT language_constant.resource_name FROM language_constant "
        f"WHERE language_constant.code = {_quoted(code.strip())} AND language_constant.targetable = TRUE LIMIT 1"
    )
    rows = await _search(login, query, "the language")
    if not rows:
        raise ValueError(f"Google Ads has no language {code!r}. Codes look like es, en or pt.")
    return str(_dig(rows[0], "languageConstant.resourceName"))


class GoogleAdsSearchLocations(_GoogleAdsTool):
    name: str = "google_ads_search_locations"
    description: str | None = (
        "Find the ID Google Ads gives to countries, regions, cities or postal codes by name, to aim a campaign or ask "
        "for keyword ideas there."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _search_locations(
            names: list[str] = Field(..., min_length=1, max_length=25, description="Names, e.g. Barcelona"),
            country_code: str | None = Field(None, description="Only places in this country, e.g. ES"),
            language_code: str = Field("en", description="Language of the names, e.g. es"),
        ) -> Any:
            login = await _login(self, needs_customer=False)
            body = _known(
                locale=language_code,
                countryCode=country_code.strip().upper() if country_code else None,
                locationNames={"names": names},
            )
            answer = await _send(login, "POST", f"{_API}/geoTargetConstants:suggest", "the location", body=body)

            def shown(suggestion: dict[str, Any]) -> dict[str, Any]:
                place = suggestion.get("geoTargetConstant") or {}
                return _known(
                    location_id=place.get("id") or _tail(place.get("resourceName")),
                    name=place.get("canonicalName") or place.get("name"),
                    type=place.get("targetType"),
                    country_code=place.get("countryCode"),
                    reach=int(suggestion.get("reach") or 0),
                    searched=suggestion.get("searchTerm"),
                )

            found = answer.get("geoTargetConstantSuggestions") or []
            # Google phases some places out: those cannot be used in anything new.
            current = [one for one in found if _dig(one, "geoTargetConstant.status") != "REMOVAL_PLANNED"]
            return {"locations": [shown(one) for one in current]}

        super().__init__(handler=_search_locations, **kwargs)


# ---------------------------------------------------------------------------
# Tools: campaigns and budgets
# ---------------------------------------------------------------------------


def _scheme(strategy: _Strategy, limits: dict[str, float | None]) -> dict[str, Any]:
    """The bidding scheme of a campaign with its limit, which has to be the one that goes with it."""
    misplaced = [name for name, value in limits.items() if value is not None and name != strategy.argument]
    if misplaced:
        takes = f"takes {strategy.argument}" if strategy.argument else "takes no target: bids go in the ad groups"
        raise ValueError(f"{', '.join(misplaced)} does not go with that bidding strategy, which {takes}.")
    value = limits.get(strategy.argument) if strategy.argument else None
    if value is None:
        return {}
    if strategy.argument == "target_roas":
        return {strategy.limit: value}
    return {strategy.limit: str(_micros(value, str(strategy.argument)))}


def _bidding() -> Any:
    return "MAXIMIZE_CLICKS takes max_cpc, MAXIMIZE_CONVERSIONS target_cpa and MAXIMIZE_CONVERSION_VALUE target_roas"


def _max_cpc() -> Any:
    return Field(None, gt=0, description="Most to pay for a click, in the currency of the account. For MAXIMIZE_CLICKS")


def _target_cpa() -> Any:
    return Field(None, gt=0, description="What to pay on average for a conversion, in the currency of the account")


def _target_roas() -> Any:
    return Field(None, gt=0, le=1_000, description="Conversion value wanted per unit spent: 3.5 is 350%")


def _moment(value: str, what: str, *, end: bool = False) -> str:
    return f"{_day(value, what)} {'23:59:59' if end else '00:00:00'}"


async def _check_new_budget(login: _Login, micros: int, currency: str) -> None:
    """Refuse a first budget that looks like an amount in micros. There is none before it to compare it with."""
    if micros < 10_000_000_000:  # one cent a day written in micros is 10,000 a day
        return
    query = (
        "SELECT campaign_budget.amount_micros FROM campaign_budget WHERE campaign_budget.period = 'DAILY' AND "
        "campaign_budget.status != 'REMOVED' ORDER BY campaign_budget.amount_micros DESC LIMIT 1"
    )
    rows = await _search(login, query, "the budgets of the account")
    largest = int(_dig(rows[0], "campaignBudget.amountMicros") or 0) if rows else 0
    if micros >= (largest * 1_000 or 1_000_000_000_000):
        others = f"The largest one of the account is {_amount(largest):,.2f}." if largest else "It would be the first."
        raise ValueError(
            f"Nothing was changed. {_amount(micros):,.2f} {currency} a day looks like a mistake. {others} Amounts are "
            f"in {currency}, not in micros. If it is right, set max_daily_budget on the tool, or create it with less "
            "and raise it."
        )


class GoogleAdsCreateCampaign(_GoogleAdsBudgetTool):
    name: str = "google_ads_create_campaign"
    description: str | None = (
        "Create a Google Ads search campaign with a daily budget of its own. It is created paused, so it spends "
        "nothing until google_ads_enable turns it on. It still needs ad groups, keywords and ads. Without location_ids "
        "it would show in the whole world."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_campaign(
            name: str = Field(
                ..., min_length=1, max_length=255, description="Name, different from the other campaigns"
            ),
            daily_budget: float = Field(
                ..., gt=0, description="Average to spend a day, in the currency of the account and not in micros: 25.5"
            ),
            currency_code: str = _currency_code(required=True),
            contains_eu_political_advertising: bool = Field(
                ...,
                description="Whether it carries political advertising in the EU. The advertiser has to declare it: ask, "
                "do not assume",
            ),
            location_ids: list[str] | None = Field(
                None, max_length=100, description="Where to show the ads: IDs of google_ads_search_locations"
            ),
            bidding_strategy: Bidding = Field("MAXIMIZE_CLICKS", description=f"How to bid. {_bidding()}"),
            max_cpc: float | None = _max_cpc(),
            target_cpa: float | None = _target_cpa(),
            target_roas: float | None = _target_roas(),
            search_partners: bool = Field(False, description="Show the ads in Google's search partner sites too"),
            display_network: bool = Field(False, description="Show the ads in websites and apps too"),
            start_date: str | None = Field(None, description="First day, as 2026-01-31. Today if left out"),
            end_date: str | None = Field(None, description="Last day, as 2026-12-31. No end if left out"),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            budget = _micros(daily_budget, "daily_budget")
            limits = {"max_cpc": max_cpc, "target_cpa": target_cpa, "target_roas": target_roas}
            strategy = _BIDDING[bidding_strategy]
            scheme = _scheme(strategy, limits)
            if start_date and end_date and _day(start_date, "start_date") > _day(end_date, "end_date"):
                raise ValueError(f"start_date {start_date} is after end_date {end_date}.")
            login = await _login(self, customer_id, login_customer_id)
            places = list(dict.fromkeys(_id(login, "geoTargetConstants", one) for one in location_ids or []))
            currency = await _currency(login)
            _check_currency(currency_code, currency)
            _check_limit(self, budget, currency)
            if self.max_daily_budget is None:
                await _check_new_budget(login, budget, currency)
            for argument in ("max_cpc", "target_cpa"):
                if limits[argument] is not None:
                    _check_bid(_micros(limits[argument] or 0, argument), argument, currency, [budget])

            # The IDs are given by Google when it creates them. Until then a negative one says which goes with which.
            budget_name, campaign_name = f"{login.account}/campaignBudgets/-1", f"{login.account}/campaigns/-2"
            declared = "CONTAINS" if contains_eu_political_advertising else "DOES_NOT_CONTAIN"
            campaign: dict[str, Any] = {
                "resourceName": campaign_name,
                "name": name,
                "advertisingChannelType": "SEARCH",
                "status": "PAUSED",
                "campaignBudget": budget_name,
                strategy.field: scheme,
                "containsEuPoliticalAdvertising": f"{declared}_EU_POLITICAL_ADVERTISING",
                "networkSettings": {
                    "targetGoogleSearch": True,
                    "targetSearchNetwork": search_partners,
                    "targetContentNetwork": display_network,
                },
            }
            if start_date:
                campaign["startDateTime"] = _moment(start_date, "start_date")
            if end_date:
                campaign["endDateTime"] = _moment(end_date, "end_date", end=True)
            own_budget = {
                "resourceName": budget_name,
                "amountMicros": str(budget),
                "deliveryMethod": "STANDARD",
                "explicitlyShared": False,
            }
            operations: list[dict[str, Any]] = [
                {"campaignBudgetOperation": {"create": own_budget}},
                {"campaignOperation": {"create": campaign}},
            ]
            operations += [
                {
                    "campaignCriterionOperation": {
                        "create": {
                            "campaign": campaign_name,
                            "location": {"geoTargetConstant": f"geoTargetConstants/{place}"},
                        }
                    }
                }
                for place in places
            ]
            made = await _mutate(login, operations, f"the campaign {name}", validate_only=validate_only)
            return _done(
                validate_only,
                _known(
                    customer_id=login.customer,
                    campaign_id=_tail(made.names[1]),
                    budget_id=_tail(made.names[0]),
                    name=name,
                    status="PAUSED",
                    daily_budget=_amount(budget),
                    currency=currency,
                    location_ids=places,
                    warning=None if places else "It has no locations, so once enabled it shows in the whole world.",
                ),
            )

        super().__init__(handler=_create_campaign, **kwargs)


class GoogleAdsUpdateCampaign(_GoogleAdsTool):
    name: str = "google_ads_update_campaign"
    description: str | None = (
        "Change the name, dates, networks or bidding of a Google Ads campaign. Only what is passed changes. A campaign "
        "that is running takes the new bidding at once. The budget is changed with google_ads_update_budget, and "
        "google_ads_enable and google_ads_pause turn it on and off."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_campaign(
            campaign_id: str = Field(..., description="Campaign to change"),
            name: str | None = Field(None, min_length=1, max_length=255, description="New name"),
            bidding_strategy: Bidding | None = Field(
                None,
                description=f"New way of bidding. {_bidding()}. Left out, a target changes the strategy it has now",
            ),
            max_cpc: float | None = _max_cpc(),
            target_cpa: float | None = _target_cpa(),
            target_roas: float | None = _target_roas(),
            currency_code: str | None = _currency_code(),
            search_partners: bool | None = Field(None, description="Show the ads in Google's search partner sites"),
            display_network: bool | None = Field(None, description="Show the ads in websites and apps"),
            start_date: str | None = Field(None, description="New first day, as 2026-01-31"),
            end_date: str | None = Field(None, description="New last day, as 2026-12-31"),
            remove_end_date: bool = Field(False, description="Leave the campaign without a last day"),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            if end_date and remove_end_date:
                raise ValueError("Pass either end_date or remove_end_date.")
            limits = {"max_cpc": max_cpc, "target_cpa": target_cpa, "target_roas": target_roas}
            bids = bidding_strategy is not None or any(value is not None for value in limits.values())
            login = await _login(self, customer_id, login_customer_id)
            campaign = _id(login, "campaigns", campaign_id)
            changes: dict[str, Any] = {}
            mask: list[str] = []
            if name:
                changes["name"], mask = name, ["name"]
            networks = {"targetSearchNetwork": search_partners, "targetContentNetwork": display_network}
            if chosen := {field: value for field, value in networks.items() if value is not None}:
                changes["networkSettings"] = chosen
                mask += [f"networkSettings.{field}" for field in chosen]
            if start_date:
                changes["startDateTime"] = _moment(start_date, "start_date")
                mask.append("startDateTime")
            if end_date:
                changes["endDateTime"] = _moment(end_date, "end_date", end=True)
            if end_date or remove_end_date:  # in the mask and not in the changes, it is cleared
                mask.append("endDateTime")
            if not mask and not bids:
                raise ValueError("There is nothing to change: pass what should be different.")

            result: dict[str, Any] = {"customer_id": login.customer, "campaign_id": campaign}
            if bids:
                before, currency = await _bidding_now(login, campaign)
                _check_currency(currency_code, currency)
                current = str(_dig(before, "campaign.biddingStrategyType"))
                strategy = _CURRENT_BIDDING.get(bidding_strategy or current)
                if not bidding_strategy and (portfolio := _dig(before, "campaign.biddingStrategy")):
                    raise ValueError(
                        f"Nothing was changed. The campaign follows the portfolio strategy {_tail(portfolio)}, which "
                        "other campaigns may share. Pass bidding_strategy to give it one of its own."
                    )
                if strategy is None:
                    raise ValueError(
                        f"Nothing was changed. The campaign bids with {current}, whose targets this tool does not "
                        "change. Pass bidding_strategy to replace it."
                    )
                scheme = _scheme(strategy, limits)
                if strategy.limit.endswith("Micros") and scheme:
                    budget = before.get("campaignBudget") or {}
                    budgets = [budget.get("amountMicros") or budget.get("totalAmountMicros")]
                    _check_bid(int(scheme[strategy.limit]), str(strategy.argument), currency, budgets)
                changes[strategy.field] = scheme
                mask.append(f"{strategy.field}.{strategy.limit}")
                result |= {
                    "currency": currency,
                    "bidding_before": {"strategy": current, **_shown_bidding(before.get("campaign"))},
                    "bidding": {"strategy": bidding_strategy or current, **_shown_bidding({strategy.field: scheme})},
                }
            update = {"resourceName": f"{login.account}/campaigns/{campaign}", **changes}
            operation = {"campaignOperation": {"update": update, "updateMask": ",".join(mask)}}
            await _mutate(login, [operation], f"the campaign {campaign}", validate_only=validate_only)
            return _done(validate_only, {**result, "changed": mask})

        super().__init__(handler=_update_campaign, **kwargs)


async def _bidding_now(login: _Login, campaign: str) -> tuple[dict[str, Any], str]:
    """How a campaign bids and what it may spend a day, with the currency of the account."""
    fields = ("bidding_strategy_type", "bidding_strategy", *_BIDDING_FIELDS)
    query = (
        f"SELECT {', '.join(f'campaign.{field}' for field in fields)}, campaign_budget.amount_micros, "
        f"campaign_budget.total_amount_micros, {_CURRENCY} FROM campaign WHERE campaign.id = {campaign} LIMIT 1"
    )
    rows = await _search(login, query, f"the campaign {campaign}")
    if not rows:
        raise ValueError(f"Nothing was changed. Account {login.customer} has no campaign {campaign}.")
    return rows[0], str(_dig(rows[0], "customer.currencyCode"))


def _check_increase(tool: Any, before: int | None, after: int, currency: str, *, allowed: bool) -> None:
    """Refuse to raise a daily budget without saying so, or by an amount that looks like a mistake."""
    if before is not None and after <= before:
        return
    now = f"{_amount(before):,.2f} {currency}" if before is not None else "an amount Google does not give"
    if not allowed:
        raise ValueError(
            f"Nothing was changed. This raises the daily budget from {now} to {_amount(after):,.2f} {currency}. If "
            "that is what was asked for, pass allow_increase."
        )
    _check_limit(tool, after, currency)
    if before and after > before * _MAX_JUMP and tool.max_daily_budget is None:
        raise ValueError(
            f"Nothing was changed. {_amount(after):,.2f} {currency} is over {_MAX_JUMP} times the daily budget there "
            f"is, {now}. Amounts are in {currency}, not in micros. If it is right, raise it in several steps, or set "
            "max_daily_budget on the tool."
        )


def _allow_increase() -> Any:
    return Field(False, description="Needed to raise the budget. Pass it only if raising it was asked for")


class GoogleAdsUpdateBudget(_GoogleAdsBudgetTool):
    name: str = "google_ads_update_budget"
    description: str | None = (
        "Change the daily budget of a Google Ads campaign, or of a budget several campaigns share. It changes at once "
        "what a running campaign may spend. Raising it needs allow_increase. It answers with the amount before and "
        "after."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_budget(
            daily_amount: float = Field(
                ..., gt=0, description="New amount a day, in the currency of the account and not in micros: 25.5"
            ),
            currency_code: str = _currency_code(required=True),
            campaign_id: str | None = Field(None, description="Campaign whose budget to change"),
            budget_id: str | None = Field(None, description="Budget to change, for one that campaigns share"),
            allow_increase: bool = _allow_increase(),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            if bool(campaign_id) == bool(budget_id):
                raise ValueError("Pass either campaign_id or budget_id.")
            amount = _micros(daily_amount, "daily_amount")
            login = await _login(self, customer_id, login_customer_id)
            if campaign_id:
                source, which = "campaign", f"campaign.id = {_id(login, 'campaigns', campaign_id)}"
            else:
                source, which = "campaign_budget", f"campaign_budget.id = {_id(login, 'campaignBudgets', budget_id)}"
            fields = ("id", "name", "amount_micros", "period", "explicitly_shared", "reference_count")
            query = (
                f"SELECT {', '.join(f'campaign_budget.{field}' for field in fields)}, {_CURRENCY} FROM {source} "
                f"WHERE {which} LIMIT 1"
            )
            rows = await _search(login, query, "the budget")
            budget = _dig(rows[0], "campaignBudget") if rows else None
            if not budget:
                raise ValueError(f"Nothing was changed. Account {login.customer} has no such budget.")
            found, currency = str(budget.get("id")), str(_dig(rows[0], "customer.currencyCode"))
            _check_currency(currency_code, currency)
            if budget.get("amountMicros") is None or budget.get("period") == "CUSTOM_PERIOD":
                raise ValueError(
                    "Nothing was changed. That is a total budget for the whole campaign, not a daily one. This tool "
                    "only changes daily budgets."
                )
            sharing = int(budget.get("referenceCount") or 0)
            if campaign_id and sharing > 1:
                raise ValueError(
                    f"Nothing was changed. {sharing} campaigns share the budget {found}. To change it for all of them "
                    f"pass budget_id {found} instead of campaign_id."
                )
            before = int(budget["amountMicros"])
            _check_increase(self, before, amount, currency, allowed=allow_increase)
            update = {"resourceName": f"{login.account}/campaignBudgets/{found}", "amountMicros": str(amount)}
            operation = {"campaignBudgetOperation": {"update": update, "updateMask": "amountMicros"}}
            await _mutate(login, [operation], f"the budget {found}", validate_only=validate_only)
            return _done(
                validate_only,
                _known(
                    customer_id=login.customer,
                    budget_id=found,
                    name=budget.get("name"),
                    daily_amount_before=_amount(before),
                    daily_amount=_amount(amount),
                    currency=currency,
                    campaigns_using_it=sharing,
                ),
            )

        super().__init__(handler=_update_budget, **kwargs)


# ---------------------------------------------------------------------------
# Tools: ad groups and ads
# ---------------------------------------------------------------------------


def _cpc_bid(what: str) -> Any:
    return Field(None, gt=0, description=f"{what}, in the currency of the account and not in micros: 0.85")


class GoogleAdsCreateAdGroup(_GoogleAdsTool):
    name: str = "google_ads_create_ad_group"
    description: str | None = (
        "Create an ad group in a Google Ads search campaign. It is created paused: google_ads_enable turns it on. It "
        "still needs keywords and ads."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_ad_group(
            campaign_id: str = Field(..., description="Campaign to create it in"),
            name: str = Field(..., min_length=1, max_length=255, description="Name, different from the others in it"),
            cpc_bid: float | None = _cpc_bid("Most to pay for a click. It only counts with MANUAL_CPC bidding"),
            currency_code: str | None = _currency_code(),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            bid = _micros(cpc_bid, "cpc_bid") if cpc_bid is not None else None
            login = await _login(self, customer_id, login_customer_id)
            campaign = _id(login, "campaigns", campaign_id)
            campaigns, currency = await _campaigns(login, [campaign])
            _check_currency(currency_code, currency)
            group: dict[str, Any] = {
                "campaign": f"{login.account}/campaigns/{campaign}",
                "name": name,
                "status": "PAUSED",
                "type": "SEARCH_STANDARD",
            }
            if bid is not None:
                _check_bid(bid, "cpc_bid", currency, [campaigns[campaign].daily or campaigns[campaign].total])
                group["cpcBidMicros"] = str(bid)
            operation = {"adGroupOperation": {"create": group}}
            made = await _mutate(login, [operation], f"the ad group {name}", validate_only=validate_only)
            return _done(
                validate_only,
                _known(
                    customer_id=login.customer,
                    ad_group_id=_tail(made.names[0]),
                    name=name,
                    campaign_id=campaign,
                    campaign=campaigns[campaign].name,
                    status="PAUSED",
                    cpc_bid=_amount(bid) if bid is not None else None,
                    currency=currency,
                ),
            )

        super().__init__(handler=_create_ad_group, **kwargs)


class GoogleAdsUpdateAdGroup(_GoogleAdsTool):
    name: str = "google_ads_update_ad_group"
    description: str | None = (
        "Change the name, bid or targets of a Google Ads ad group. Only what is passed changes, and in a running ad "
        "group it counts at once. It answers with the bids before."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_ad_group(
            ad_group_id: str = Field(..., description="Ad group to change"),
            name: str | None = Field(None, min_length=1, max_length=255, description="New name"),
            cpc_bid: float | None = _cpc_bid("Most to pay for a click. It only counts with MANUAL_CPC bidding"),
            target_cpa: float | None = _target_cpa(),
            target_roas: float | None = _target_roas(),
            currency_code: str | None = _currency_code(),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            if name is None and cpc_bid is None and target_cpa is None and target_roas is None:
                raise ValueError("There is nothing to change: pass what should be different.")
            login = await _login(self, customer_id, login_customer_id)
            group = _id(login, "adGroups", ad_group_id)
            row = await _one_ad_group(login, group)
            bids = await _check_ad_group_bids(login, row, currency_code, cpc_bid=cpc_bid, target_cpa=target_cpa)
            changes: dict[str, Any] = _known(name=name, targetRoas=target_roas)
            fields = {"cpc_bid": "cpcBidMicros", "target_cpa": "targetCpaMicros"}
            changes |= {fields[one]: str(micros) for one, micros in bids.items()}
            update = {"resourceName": f"{login.account}/adGroups/{group}", **changes}
            operation = {"adGroupOperation": {"update": update, "updateMask": ",".join(changes)}}
            await _mutate(login, [operation], f"the ad group {group}", validate_only=validate_only)
            now = row.get("adGroup") or {}

            def shown(source: dict[str, Any]) -> dict[str, Any]:
                return _known(
                    name=source.get("name"),
                    cpc_bid=_money(source, "cpcBidMicros"),
                    target_cpa=_money(source, "targetCpaMicros"),
                    target_roas=source.get("targetRoas"),
                )

            return _done(
                validate_only,
                {
                    "customer_id": login.customer,
                    "ad_group_id": group,
                    "currency": _dig(row, "customer.currencyCode"),
                    "before": shown({field: now.get(field) for field in changes}),
                    "after": shown(changes),
                },
            )

        super().__init__(handler=_update_ad_group, **kwargs)


def _assets(
    what: str, texts: list[str], pins: dict[str, str], least: int, most: int, longest: int
) -> tuple[list[dict[str, str]], list[str]]:
    """The headlines or the descriptions as Google takes them, and what is wrong with them."""
    clean = [text.strip() for text in texts]
    problems = []
    if not least <= len(clean) <= most:
        problems.append(f"there have to be {least} to {most} {what}, not {len(clean)}")
    if len({text.casefold() for text in clean}) < len(clean) or "" in clean:
        problems.append(f"no {what} can be empty or repeated")
    # What is between braces is replaced when the ad shows, so its length there says nothing.
    problems += [
        f"{text!r} has {len(text)} characters, and {what} have {longest} at most"
        for text in clean
        if len(text) > longest and "{" not in text
    ]
    assets = [{"text": text, **({"pinnedField": pins[text]} if text in pins else {})} for text in clean]
    kind = "HEADLINE" if what == "headlines" else "DESCRIPTION"
    problems += [
        f"{asset['text']!r} is one of the {what} and cannot go in {asset['pinnedField']}"
        for asset in assets
        if "pinnedField" in asset and not asset["pinnedField"].startswith(kind)
    ]
    return assets, problems


def _web_address(url: str) -> str:
    if not re.fullmatch(r"https?://[^\s/]+\S*", url.strip()):
        raise ValueError(f"{url!r} is not the address of a page, such as https://example.com/shoes.")
    return url.strip()


def _check_paths(path1: str | None, path2: str | None) -> list[str]:
    problems = [f"{path!r} is over the 15 characters of a path" for path in (path1, path2) if path and len(path) > 15]
    return problems + (["path2 needs path1"] if path2 and not path1 else [])


def _refuse(problems: list[str]) -> None:
    if problems:
        raise ValueError(f"Nothing was sent. The ad is not as Google takes it: {_first(problems)}")


def _pins() -> Any:
    return Field(
        None,
        description="Texts that always go in the same place, each with it, e.g. {'Free shipping': 'HEADLINE_1'}",
    )


class GoogleAdsCreateAd(_GoogleAdsTool):
    name: str = "google_ads_create_ad"
    description: str | None = (
        "Create a responsive search ad in a Google Ads ad group: Google combines its headlines and descriptions. It is "
        "created paused: google_ads_enable turns it on. Google reviews it before showing it."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _create_ad(
            ad_group_id: str = Field(..., description="Ad group to create it in"),
            final_url: str = Field(..., description="Page the ad leads to"),
            headlines: list[str] = Field(..., description="3 to 15 different headlines, of 30 characters at most"),
            descriptions: list[str] = Field(..., description="2 to 4 different descriptions, of 90 characters at most"),
            path1: str | None = Field(None, description="First part of the path shown after the domain, 15 at most"),
            path2: str | None = Field(None, description="Second part of the path shown, 15 at most"),
            pins: dict[str, Pin] | None = _pins(),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            fixed = {text.strip(): place for text, place in (pins or {}).items()}
            titles, problems = _assets("headlines", headlines, fixed, 3, 15, 30)
            texts, more = _assets("descriptions", descriptions, fixed, 2, 4, 90)
            unknown = [text for text in fixed if text not in {asset["text"] for asset in (*titles, *texts)}]
            problems += [f"{text!r} is pinned and is not one of the texts" for text in unknown]
            _refuse(problems + more + _check_paths(path1, path2))
            address = _web_address(final_url)
            login = await _login(self, customer_id, login_customer_id)
            group = _id(login, "adGroups", ad_group_id)
            ad = {
                "finalUrls": [address],
                "responsiveSearchAd": {
                    "headlines": titles,
                    "descriptions": texts,
                    **_known(path1=path1, path2=path2),
                },
            }
            create = {"adGroup": f"{login.account}/adGroups/{group}", "status": "PAUSED", "ad": ad}
            operation = {"adGroupAdOperation": {"create": create}}
            made = await _mutate(login, [operation], "the ad", validate_only=validate_only)
            return _done(
                validate_only,
                _known(customer_id=login.customer, ad_id=_tail(made.names[0]), ad_group_id=group, status="PAUSED"),
            )

        super().__init__(handler=_create_ad, **kwargs)


class GoogleAdsUpdateAd(_GoogleAdsTool):
    name: str = "google_ads_update_ad"
    description: str | None = (
        "Change the texts or the page of a Google Ads responsive search ad. A list that is passed replaces the whole "
        "list, so include the texts to keep: google_ads_list_ads has them. Texts that stay keep the place they were "
        "pinned to, unless pins is passed. Google reviews the ad again, and a running one changes at once."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_ad(
            ad_id: str = Field(..., description="Ad to change, as google_ads_list_ads gives it: 123~456"),
            headlines: list[str] | None = Field(None, description="All the headlines it will have, 3 to 15"),
            descriptions: list[str] | None = Field(None, description="All the descriptions it will have, 2 to 4"),
            final_url: str | None = Field(None, description="New page the ad leads to"),
            path1: str | None = Field(None, description="New first part of the path shown after the domain"),
            path2: str | None = Field(None, description="New second part of the path shown"),
            pins: dict[str, Pin] | None = _pins(),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            if all(value is None for value in (headlines, descriptions, final_url, path1, path2, pins)):
                raise ValueError("There is nothing to change: pass what should be different.")
            address = _web_address(final_url) if final_url else None
            login = await _login(self, customer_id, login_customer_id)
            group, ad = _id(login, "adGroupAds", ad_id).split("~")
            query = (
                f"SELECT ad_group_ad.ad.id, ad_group_ad.ad.type, ad_group_ad.ad.final_urls, {', '.join(_AD_TEXTS)} "
                f"FROM ad_group_ad WHERE ad_group.id = {group} AND ad_group_ad.ad.id = {ad} LIMIT 1"
            )
            rows = await _search(login, query, f"the ad {ad_id}")
            if not rows:
                raise ValueError(f"Nothing was changed. Account {login.customer} has no ad {ad_id}.")
            if (kind := _dig(rows[0], "adGroupAd.ad.type")) != "RESPONSIVE_SEARCH_AD":
                raise ValueError(f"Nothing was changed. This only changes responsive search ads, and that is a {kind}.")
            now = _dig(rows[0], "adGroupAd.ad.responsiveSearchAd") or {}
            old = {"headlines": now.get("headlines") or [], "descriptions": now.get("descriptions") or []}
            kept = {
                str(asset.get("text")): place
                for asset in (*old["headlines"], *old["descriptions"])
                if (place := _pinned(asset))
            }
            fixed = kept if pins is None else {text.strip(): place for text, place in pins.items()}

            changes: dict[str, Any] = {}
            problems: list[str] = []
            for what, given, bounds in (
                ("headlines", headlines, (3, 15, 30)),
                ("descriptions", descriptions, (2, 4, 90)),
            ):
                # New pins are written with the texts they are in, passed or not.
                if given is not None or pins is not None:
                    texts = given if given is not None else [str(asset.get("text", "")) for asset in old[what]]
                    changes[what], wrong = _assets(what, texts, fixed, *bounds)
                    problems += wrong
            if pins is not None:
                written = {asset["text"] for what in ("headlines", "descriptions") for asset in changes[what]}
                problems += [f"{text!r} is pinned and is not one of the texts" for text in fixed if text not in written]
            changes |= {name: value for name, value in (("path1", path1), ("path2", path2)) if value is not None}
            _refuse(problems + _check_paths(path1 or now.get("path1"), path2))
            update: dict[str, Any] = {"resourceName": f"{login.account}/ads/{ad}"}
            mask = [f"responsiveSearchAd.{name}" for name in changes]
            if changes:
                update["responsiveSearchAd"] = changes
            if address:
                update["finalUrls"] = [address]
                mask.append("finalUrls")
            operation = {"adOperation": {"update": update, "updateMask": ",".join(mask)}}
            await _mutate(login, [operation], f"the ad {ad_id}", validate_only=validate_only)
            shown = {name: _shown_texts(value) if isinstance(value, list) else value for name, value in changes.items()}
            before = {name: _shown_texts(now.get(name)) if name in old else now.get(name) for name in changes}
            if address:
                shown["final_url"] = address
                before["final_url"] = next(iter(_dig(rows[0], "adGroupAd.ad.finalUrls") or []), None)
            return _done(
                validate_only,
                {
                    "customer_id": login.customer,
                    "ad_id": f"{group}~{ad}",
                    "changed": shown,
                    "before": before,
                },
            )

        super().__init__(handler=_update_ad, **kwargs)


# ---------------------------------------------------------------------------
# Tools: keywords
# ---------------------------------------------------------------------------


def _keyword_texts(keywords: list[str]) -> list[str]:
    """The keywords without repeating any, or what is wrong with them."""
    texts = list(dict.fromkeys(" ".join(keyword.split()) for keyword in keywords))
    problems = []
    for text in texts:
        if not text:
            problems.append("a keyword is empty")
        elif text[0] in "[\"'-+" or text[-1] in "]\"'":
            problems.append(f"{text!r}: write only the words, and say how they match in match_type")
        elif len(text) > 80 or len(text.split()) > 10:
            problems.append(f"{text!r} is over 80 characters or 10 words")
    if problems:
        raise ValueError(f"Nothing was sent. {_first(problems)}")
    return texts


async def _add(
    login: _Login, texts: list[str], operations: list[dict[str, Any]], what: str, key: str, *, validate_only: bool
) -> dict[str, Any]:
    """Add what can be added out of a list, and say what could not and why."""
    made = await _mutate(login, operations, what, validate_only=validate_only, partial_failure=True)
    refused: dict[int, list[_Failure]] = {}
    for failure in made.failures:
        refused.setdefault(failure.operation if failure.operation is not None else -1, []).append(failure)
    if loose := refused.pop(-1, []):
        # Google does not say which ones it is about, so nothing can be told of any of them.
        problem = f"Google refused some of {what} without saying which. {'' if validate_only else _maybe_made(what)}"
        raise GoogleAdsError(f"{problem.strip()} {_explained(loose)}", codes=[failure.code for failure in loose])
    if len(refused) >= len(texts):
        codes = [failure.code for failure in made.failures]
        raise GoogleAdsError(f"Google accepted none of {what}. {_explained(made.failures)}", codes=codes)
    good = [index for index in range(len(texts)) if index not in refused]
    shown = [_known(text=texts[index], **{key: _tail(made.names[index])}) for index in good]
    failed = [{"text": texts[index], "problem": _explained(refused[index])} for index in sorted(refused)]
    return _done(validate_only, _known(customer_id=login.customer, added=shown, failed=failed))


class GoogleAdsAddKeywords(_GoogleAdsTool):
    name: str = "google_ads_add_keywords"
    description: str | None = (
        "Add keywords to a Google Ads ad group, all with the same match type and bid. They are created paused: "
        "google_ads_enable turns them on. The ones Google accepts are added even if it refuses others, and the answer "
        "says which and why."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _add_keywords(
            ad_group_id: str = Field(..., description="Ad group to add them to"),
            keywords: list[str] = Field(
                ..., min_length=1, max_length=500, description="The keywords, only the words: no brackets or quotes"
            ),
            match_type: MatchType = Field(
                ..., description="How close a search has to be: EXACT the closest, PHRASE, or BROAD the widest"
            ),
            cpc_bid: float | None = _cpc_bid("Most to pay for a click on them. The one of the ad group if left out"),
            currency_code: str | None = _currency_code(),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            texts = _keyword_texts(keywords)
            login = await _login(self, customer_id, login_customer_id)
            group = _id(login, "adGroups", ad_group_id)
            row = await _one_ad_group(login, group)
            bids = await _check_ad_group_bids(login, row, currency_code, cpc_bid=cpc_bid)
            bid = {"cpcBidMicros": str(bids["cpc_bid"])} if bids else {}
            operations = [
                {
                    "adGroupCriterionOperation": {
                        "create": {
                            "adGroup": f"{login.account}/adGroups/{group}",
                            "status": "PAUSED",
                            "keyword": {"text": text, "matchType": match_type},
                            **bid,
                        }
                    }
                }
                for text in texts
            ]
            added = await _add(login, texts, operations, "the keywords", "keyword_id", validate_only=validate_only)
            money = (
                {"cpc_bid": _amount(bids["cpc_bid"]), "currency": _dig(row, "customer.currencyCode")} if bids else {}
            )
            return {**added, "ad_group_id": group, "match_type": match_type, "status": "PAUSED", **money}

        super().__init__(handler=_add_keywords, **kwargs)


class GoogleAdsUpdateKeywordBids(_GoogleAdsTool):
    name: str = "google_ads_update_keyword_bids"
    description: str | None = (
        "Change the most to pay for a click on some Google Ads keywords, all to the same amount. In running keywords "
        "it counts at once. It answers with the bid each one had."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _update_keyword_bids(
            keyword_ids: list[str] = Field(
                ...,
                min_length=1,
                max_length=500,
                description="Keywords as google_ads_list_keywords gives them: 123~456",
            ),
            cpc_bid: float = Field(
                ..., gt=0, description="Most to pay for a click, in the currency of the account and not in micros: 0.85"
            ),
            currency_code: str | None = _currency_code(),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            bid = _micros(cpc_bid, "cpc_bid")
            login = await _login(self, customer_id, login_customer_id)
            ids = list(dict.fromkeys(_id(login, "adGroupCriteria", one) for one in keyword_ids))
            names = {f"{login.account}/adGroupCriteria/{one}": one for one in ids}
            query = (
                "SELECT ad_group_criterion.resource_name, ad_group_criterion.keyword.text, ad_group_criterion.negative, "
                f"ad_group_criterion.effective_cpc_bid_micros, campaign.id, {_CURRENCY} FROM ad_group_criterion WHERE "
                f"ad_group_criterion.resource_name {_any_of(_quoted(name) for name in names)} LIMIT {len(names)}"
            )
            rows = await _search(login, query, "the keywords")
            found = {str(_dig(row, "adGroupCriterion.resourceName")): row for row in rows}
            if missing := [one for name, one in names.items() if name not in found]:
                raise ValueError(f"Nothing was changed. Account {login.customer} has no keyword {', '.join(missing)}.")
            if negative := [names[name] for name, row in found.items() if _dig(row, "adGroupCriterion.negative")]:
                raise ValueError(
                    f"Nothing was changed. {', '.join(negative)} are negative keywords, which have no bid."
                )
            campaigns, currency = await _campaigns(login, (str(_dig(row, "campaign.id")) for row in found.values()))
            _check_currency(currency_code, currency)
            _check_bid(bid, "cpc_bid", currency, [one.daily or one.total for one in campaigns.values()])
            operations = [
                {
                    "adGroupCriterionOperation": {
                        "update": {"resourceName": name, "cpcBidMicros": str(bid)},
                        "updateMask": "cpcBidMicros",
                    }
                }
                for name in names
            ]
            await _mutate(login, operations, "the bids", validate_only=validate_only)
            changed = [
                _known(
                    keyword_id=one,
                    text=_dig(found[name], "adGroupCriterion.keyword.text"),
                    cpc_bid_before=_money(found[name], "adGroupCriterion.effectiveCpcBidMicros"),
                )
                for name, one in names.items()
            ]
            return _done(
                validate_only,
                {"customer_id": login.customer, "cpc_bid": _amount(bid), "currency": currency, "keywords": changed},
            )

        super().__init__(handler=_update_keyword_bids, **kwargs)


class GoogleAdsAddNegativeKeywords(_GoogleAdsTool):
    name: str = "google_ads_add_negative_keywords"
    description: str | None = (
        "Add negative keywords to a Google Ads campaign, an ad group or a shared list, so their ads stop showing for "
        "those searches. They count at once. A broad one can stop much more than expected. The ones Google accepts are "
        "added even if it refuses others."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _add_negative_keywords(
            keywords: list[str] = Field(
                ..., min_length=1, max_length=500, description="The keywords, only the words: no brackets or quotes"
            ),
            match_type: MatchType = Field(
                ...,
                description="EXACT stops only that search, PHRASE those that contain it in that order, BROAD those with "
                "all its words",
            ),
            campaign_id: str | None = Field(None, description="Campaign to add them to"),
            ad_group_id: str | None = Field(None, description="Ad group to add them to"),
            list_id: str | None = Field(None, description="Shared list to add them to"),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            if sum(map(bool, (campaign_id, ad_group_id, list_id))) != 1:
                raise ValueError("Pass one of campaign_id, ad_group_id or list_id.")
            texts = _keyword_texts(keywords)
            login = await _login(self, customer_id, login_customer_id)
            if campaign_id:
                kind, owner = "campaignCriterionOperation", {"campaign": _name(login, "campaigns", campaign_id)}
            elif ad_group_id:
                kind, owner = "adGroupCriterionOperation", {"adGroup": _name(login, "adGroups", ad_group_id)}
            else:
                kind, owner = "sharedCriterionOperation", {"sharedSet": _name(login, "sharedSets", list_id)}
            negative = {} if list_id else {"negative": True}
            operations = [
                {kind: {"create": {**owner, **negative, "keyword": {"text": text, "matchType": match_type}}}}
                for text in texts
            ]
            added = await _add(
                login, texts, operations, "the negative keywords", "negative_keyword_id", validate_only=validate_only
            )
            return {**added, "match_type": match_type}

        super().__init__(handler=_add_negative_keywords, **kwargs)


# ---------------------------------------------------------------------------
# Tools: turning on and off, and removing
# ---------------------------------------------------------------------------

_MAX_THINGS = 500
#: Argument of each thing that can be turned on and off, with its collection and its operation.
_THINGS = {
    "campaign_ids": ("campaigns", "campaignOperation"),
    "ad_group_ids": ("adGroups", "adGroupOperation"),
    "ad_ids": ("adGroupAds", "adGroupAdOperation"),
    "keyword_ids": ("adGroupCriteria", "adGroupCriterionOperation"),
    "asset_group_ids": ("assetGroups", "assetGroupOperation"),
    "campaign_negative_keyword_ids": ("campaignCriteria", "campaignCriterionOperation"),
    "ad_group_negative_keyword_ids": ("adGroupCriteria", "adGroupCriterionOperation"),
    "list_negative_keyword_ids": ("sharedCriteria", "sharedCriterionOperation"),
}


def _things(what: str) -> Any:
    return Field(None, max_length=_MAX_THINGS, description=what)


def _chosen(login: _Login, given: dict[str, list[str] | None]) -> dict[str, list[str]]:
    chosen = {
        argument: list(dict.fromkeys(_id(login, _THINGS[argument][0], one) for one in ids))
        for argument, ids in given.items()
        if ids
    }
    if not chosen:
        raise ValueError(f"Pass at least one of {', '.join(given)}.")
    return chosen


async def _switch(login: _Login, chosen: dict[str, list[str]], status: str, *, validate_only: bool) -> None:
    operations = [
        {
            _THINGS[argument][1]: {
                "update": {"resourceName": f"{login.account}/{_THINGS[argument][0]}/{one}", "status": status},
                "updateMask": "status",
            }
        }
        for argument, ids in chosen.items()
        for one in ids
    ]
    await _mutate(login, operations, "what was asked for", validate_only=validate_only)


class GoogleAdsEnable(_GoogleAdsTool):
    name: str = "google_ads_enable"
    description: str | None = (
        "Turn on Google Ads campaigns, ad groups, ads, keywords or asset groups. This starts spending money: something "
        "shows when it, its ad group and its campaign are all on. All in one go: if Google refuses one, none is turned "
        "on. It answers with the budget of the campaigns."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _enable(
            campaign_ids: list[str] | None = _things("Campaigns to turn on"),
            ad_group_ids: list[str] | None = _things("Ad groups to turn on"),
            ad_ids: list[str] | None = _things("Ads to turn on, as 123~456"),
            keyword_ids: list[str] | None = _things("Keywords to turn on, as 123~456"),
            asset_group_ids: list[str] | None = _things("Asset groups to turn on"),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            login = await _login(self, customer_id, login_customer_id)
            given = {
                "campaign_ids": campaign_ids,
                "ad_group_ids": ad_group_ids,
                "ad_ids": ad_ids,
                "keyword_ids": keyword_ids,
                "asset_group_ids": asset_group_ids,
            }
            chosen = _chosen(login, given)
            result: dict[str, Any] = {"customer_id": login.customer, "enabled": chosen}
            if ids := chosen.get("campaign_ids"):
                campaigns, currency = await _campaigns(login, ids)
                if removed := [one for one in ids if campaigns[one].status == "REMOVED"]:
                    raise ValueError(f"Nothing was changed. {', '.join(removed)} was removed, and that is for good.")
                result |= {
                    "currency": currency,
                    "campaigns": [
                        _known(
                            campaign_id=one,
                            name=campaigns[one].name,
                            status_before=campaigns[one].status,
                            daily_budget=_amount(campaigns[one].daily) if campaigns[one].daily else None,
                            total_budget=_amount(campaigns[one].total) if campaigns[one].total else None,
                        )
                        for one in ids
                    ],
                }
            await _switch(login, chosen, "ENABLED", validate_only=validate_only)
            return _done(validate_only, result)

        super().__init__(handler=_enable, **kwargs)


class GoogleAdsPause(_GoogleAdsTool):
    name: str = "google_ads_pause"
    description: str | None = (
        "Pause Google Ads campaigns, ad groups, ads, keywords or asset groups. They stop showing and spending, and "
        "google_ads_enable turns them on again. All in one go: if Google refuses one, none is paused."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _pause(
            campaign_ids: list[str] | None = _things("Campaigns to pause"),
            ad_group_ids: list[str] | None = _things("Ad groups to pause"),
            ad_ids: list[str] | None = _things("Ads to pause, as 123~456"),
            keyword_ids: list[str] | None = _things("Keywords to pause, as 123~456"),
            asset_group_ids: list[str] | None = _things("Asset groups to pause"),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            login = await _login(self, customer_id, login_customer_id)
            given = {
                "campaign_ids": campaign_ids,
                "ad_group_ids": ad_group_ids,
                "ad_ids": ad_ids,
                "keyword_ids": keyword_ids,
                "asset_group_ids": asset_group_ids,
            }
            chosen = _chosen(login, given)
            await _switch(login, chosen, "PAUSED", validate_only=validate_only)
            return _done(validate_only, {"customer_id": login.customer, "paused": chosen})

        super().__init__(handler=_pause, **kwargs)


class GoogleAdsRemove(_GoogleAdsTool):
    name: str = "google_ads_remove"
    description: str | None = (
        "Remove Google Ads campaigns, ad groups, ads, keywords, asset groups or negative keywords for good: they cannot "
        "be brought back, only created again. To stop something for a while use google_ads_pause. Without a negative "
        "keyword the ads show again for that search. All in one go: if Google refuses one, none is removed."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _remove(
            campaign_ids: list[str] | None = _things("Campaigns to remove, with all that is in them"),
            ad_group_ids: list[str] | None = _things("Ad groups to remove, with all that is in them"),
            ad_ids: list[str] | None = _things("Ads to remove, as 123~456"),
            keyword_ids: list[str] | None = _things("Keywords to remove, as 123~456"),
            asset_group_ids: list[str] | None = _things("Asset groups to remove"),
            campaign_negative_keyword_ids: list[str] | None = _things("Negative keywords of campaigns, as 123~456"),
            ad_group_negative_keyword_ids: list[str] | None = _things("Negative keywords of ad groups, as 123~456"),
            list_negative_keyword_ids: list[str] | None = _things("Negative keywords of shared lists, as 123~456"),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            login = await _login(self, customer_id, login_customer_id)
            given = {
                "campaign_ids": campaign_ids,
                "ad_group_ids": ad_group_ids,
                "ad_ids": ad_ids,
                "keyword_ids": keyword_ids,
                "asset_group_ids": asset_group_ids,
                "campaign_negative_keyword_ids": campaign_negative_keyword_ids,
                "ad_group_negative_keyword_ids": ad_group_negative_keyword_ids,
                "list_negative_keyword_ids": list_negative_keyword_ids,
            }
            chosen = _chosen(login, given)
            if ids := chosen.get("campaign_negative_keyword_ids"):
                await _check_negative(login, ids)
            operations = [
                {_THINGS[argument][1]: {"remove": f"{login.account}/{_THINGS[argument][0]}/{one}"}}
                for argument, ids in chosen.items()
                for one in ids
            ]
            await _mutate(login, operations, "what was asked for", validate_only=validate_only)
            return _done(validate_only, {"customer_id": login.customer, "removed": chosen})

        super().__init__(handler=_remove, **kwargs)


async def _check_negative(login: _Login, ids: list[str]) -> None:
    """Refuse to remove what is not a negative keyword.

    The locations of a campaign have the same kind of ID, and without them it would show in the whole world.
    """
    names = [_quoted(f"{login.account}/campaignCriteria/{one}") for one in ids]
    query = (
        "SELECT campaign_criterion.resource_name FROM campaign_criterion WHERE campaign_criterion.type = 'KEYWORD' "
        f"AND campaign_criterion.negative = TRUE AND campaign_criterion.resource_name {_any_of(names)} "
        f"LIMIT {len(names)}"
    )
    rows = await _search(login, query, "the negative keywords")
    found = {_tail(_dig(row, "campaignCriterion.resourceName")) for row in rows}
    if wrong := [one for one in ids if one not in found]:
        raise ValueError(f"Nothing was removed. {', '.join(wrong)} is not a negative keyword of a campaign.")


# ---------------------------------------------------------------------------
# Tools: acting on recommendations
# ---------------------------------------------------------------------------


def _budget_change(advice: Any) -> tuple[int | None, int] | None:
    """The daily budget a recommendation would replace and the one it would set, wherever it says them."""
    if not isinstance(advice, dict):
        return None
    if advice.get("recommendedBudgetAmountMicros") is not None:
        current = advice.get("currentBudgetAmountMicros")
        return int(current) if current is not None else None, int(advice["recommendedBudgetAmountMicros"])
    return next((change for inner in advice.values() if (change := _budget_change(inner))), None)


class GoogleAdsApplyRecommendation(_GoogleAdsBudgetTool):
    name: str = "google_ads_apply_recommendation"
    description: str | None = (
        "Apply one of Google's recommendations to a Google Ads account, as google_ads_list_recommendations describes "
        "it. It changes the account at once and many raise the spend, by budget, bids, targets or new keywords. One "
        "that raises a budget needs allow_increase. Google has no way to try it first."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _apply_recommendation(
            recommendation_id: str = Field(..., description="ID of the recommendation"),
            allow_increase: bool = _allow_increase(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            login = await _login(self, customer_id, login_customer_id)
            name = _recommendation(login, recommendation_id)
            fields = ("resource_name", "type", "campaign", "campaigns", "ad_group", "campaign_budget", "impact")
            query = (
                f"SELECT {', '.join(f'recommendation.{field}' for field in (*fields, *_RECOMMENDED))}, {_CURRENCY} "
                f"FROM recommendation WHERE recommendation.resource_name = {_quoted(name)} LIMIT 1"
            )
            rows = await _search(login, query, "the recommendation")
            if not rows:
                raise ValueError("Nothing was changed. That recommendation is no longer there: list them again.")
            currency = str(_dig(rows[0], "customer.currencyCode"))
            advice = rows[0].get("recommendation") or {}
            if change := _budget_change({key: value for key, value in advice.items() if key != "impact"}):
                _check_increase(self, *change, currency, allowed=allow_increase)
            elif "BUDGET" in str(advice.get("type")) and not allow_increase:
                raise ValueError(
                    "Nothing was changed. This recommendation is about the budget and does not say the amount. If "
                    "raising it was asked for, pass allow_increase."
                )
            url = f"{_API}/{login.account}/recommendations:apply"
            body = {"operations": [{"resourceName": name}]}
            await _send(login, "POST", url, "the account", body=body, write=True)
            return {
                "customer_id": login.customer,
                "currency": currency,
                "applied": _shown_recommendation(rows[0]),
            }

        super().__init__(handler=_apply_recommendation, **kwargs)


class GoogleAdsDismissRecommendations(_GoogleAdsTool):
    name: str = "google_ads_dismiss_recommendations"
    description: str | None = (
        "Dismiss recommendations of a Google Ads account, so Google stops showing them. Nothing else changes, though "
        "the optimization score does."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _dismiss_recommendations(
            recommendation_ids: list[str] = Field(
                ..., min_length=1, max_length=100, description="IDs of the recommendations, all of the same type"
            ),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            login = await _login(self, customer_id, login_customer_id)
            names = list(dict.fromkeys(_recommendation(login, one) for one in recommendation_ids))
            url = f"{_API}/{login.account}/recommendations:dismiss"
            body = {"operations": [{"resourceName": name} for name in names]}
            await _send(login, "POST", url, "the recommendations", body=body, write=True)
            return {"customer_id": login.customer, "dismissed": [_tail(name) for name in names]}

        super().__init__(handler=_dismiss_recommendations, **kwargs)


# ---------------------------------------------------------------------------
# Tools: uploading conversions
# ---------------------------------------------------------------------------

#: What Google takes in a request.
_MAX_EVENTS = 2_000
_GMAIL = ("gmail.com", "googlemail.com")


class _Conversion(BaseModel):
    """A sale or a lead that came from an ad and was closed elsewhere."""

    model_config = ConfigDict(extra="forbid")

    time: str = Field(description="When it happened, with its time zone: 2026-01-31T18:30:00+01:00")
    gclid: str | None = Field(None, description="Google click ID kept from the visit. The surest way to match it")
    gbraid: str | None = Field(None, description="Click ID of an iOS app visit, instead of gclid")
    wbraid: str | None = Field(None, description="Click ID of an iOS web visit, instead of gclid")
    email: str | None = Field(None, description="Email of the person. It is hashed before it is sent")
    phone: str | None = Field(None, description="Phone with its country code, +34600000000. Hashed before it is sent")
    first_name: str | None = Field(None, description="First name, with the other three of the address. Hashed too")
    last_name: str | None = Field(None, description="Last name. Hashed too")
    postal_code: str | None = Field(None, description="Postal code of the person")
    country_code: str | None = Field(None, description="Country of the person, e.g. ES")
    value: float | None = Field(None, ge=0, allow_inf_nan=False, description="What it is worth, e.g. 149.9")
    currency_code: str | None = Field(None, description="Currency of value, e.g. EUR. Google converts it")
    transaction_id: str | None = Field(
        None, description="Your ID of the order. With it, sending the same conversion twice does not count it twice"
    )


def _hashed(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _hashed_email(email: str) -> str | None:
    """An email as Google wants it before hashing, hashed. None if it is not one."""
    text = re.sub(r"\s", "", email).lower()
    if _SHA256.fullmatch(text):
        return text
    local, _, domain = text.rpartition("@")
    if domain in _GMAIL:  # Gmail ignores the dots and what follows a plus. Other providers may not
        local = local.split("+", 1)[0].replace(".", "")
    return _hashed(f"{local}@{domain}") if local and "." in domain and "@" not in local else None


def _hashed_phone(phone: str) -> str | None:
    """A phone in E.164, hashed. None without its country code, which cannot be guessed."""
    text = phone.strip()
    if _SHA256.fullmatch(text):
        return text.lower()
    # The (0) of +44 (0)20 is dialled only inside the country. An extension is not part of the number.
    match = re.fullmatch(r"\+([0-9 ().\-]+)", re.sub(r"\s|\(0\)", " ", text))
    digits = re.sub(r"[^0-9]", "", match.group(1)) if match else ""
    return _hashed(f"+{digits}") if 7 <= len(digits) <= 15 else None


def _hashed_name(name: str) -> str | None:
    text = name.strip().lower()
    return text if _SHA256.fullmatch(text) else _hashed(text) if text else None


def _event(conversion: _Conversion, source: str) -> tuple[dict[str, Any], list[str]]:
    """A conversion as the Data Manager API takes it, and what is wrong with it. It never repeats personal data."""
    problems = []
    event: dict[str, Any] = {"eventSource": source}
    try:
        moment = datetime.fromisoformat(conversion.time.strip())
    except ValueError:
        moment = None
    if moment is None or moment.tzinfo is None:
        problems.append("time has to be a date and time with its time zone, such as 2026-01-31T18:30:00+01:00")
    else:
        event["eventTimestamp"] = moment.isoformat()

    clicks = _known(gclid=conversion.gclid, gbraid=conversion.gbraid, wbraid=conversion.wbraid)
    if len(clicks) > 1:
        problems.append("only one of gclid, gbraid and wbraid can be passed")
    if clicks:
        event["adIdentifiers"] = clicks

    people: list[dict[str, Any]] = []
    if conversion.email:
        email = _hashed_email(conversion.email)
        problems += [] if email else ["email is not one"]
        people.append({"emailAddress": email})
    if conversion.phone:
        phone = _hashed_phone(conversion.phone)
        problems += [] if phone else ["phone has to be only the number with its country code, as +34600000000"]
        people.append({"phoneNumber": phone})
    address = _known(
        givenName=_hashed_name(conversion.first_name or ""),
        familyName=_hashed_name(conversion.last_name or ""),
        postalCode=(conversion.postal_code or "").strip(),
        regionCode=(conversion.country_code or "").strip().upper(),
    )
    if len(address) == 4:
        people.append({"address": address})
        if not re.fullmatch(r"[A-Z]{2}", address["regionCode"]):
            problems.append("country_code has two letters, such as ES")
    elif address:
        problems.append("first_name, last_name, postal_code and country_code go together")
    if people:
        event["userData"] = {"userIdentifiers": people}
    if not clicks and not people:
        problems.append("it needs a click ID, an email, a phone or an address, or Google cannot match it to an ad")

    if conversion.value is not None:
        code = (conversion.currency_code or "").strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", code):
            problems.append("value needs its currency_code, such as EUR")
        event |= {"conversionValue": conversion.value, "currency": code}
    if conversion.transaction_id:
        event["transactionId"] = conversion.transaction_id
    return event, problems


def _ads_account(customer: str | None) -> dict[str, Any]:
    return {"accountType": "GOOGLE_ADS", "accountId": customer}


class GoogleAdsUploadConversions(_GoogleAdsTool):
    name: str = "google_ads_upload_conversions"
    description: str | None = (
        "Tell Google Ads which sales or leads closed elsewhere (a CRM, a shop, a call) came from its ads. Emails, phones "
        "and names are normalized and hashed with SHA-256 before they leave. Google refuses them all if one is wrong, "
        "and matches them later: google_ads_get_upload_status says how it went some 30 minutes after. An upload cannot "
        "be undone."
    )

    def __init__(self, **kwargs: Any) -> None:
        async def _upload_conversions(
            conversion_action_id: str = Field(
                ..., description="What to count them as: a takes_uploads one of google_ads_list_conversion_actions"
            ),
            conversions: list[_Conversion] = Field(
                ..., min_length=1, max_length=_MAX_EVENTS, description="The conversions to upload"
            ),
            event_source: EventSource = Field(..., description="Where they were closed. OTHER if it is none of them"),
            ad_user_data_consent: Consent | None = Field(
                None,
                description="Whether these people let their data be sent to Google for ads. Google asks for it in the "
                "European Economic Area. Do not assume it",
            ),
            ad_personalization_consent: Consent | None = Field(
                None, description="Whether they let it be used to personalize ads. Do not assume it"
            ),
            validate_only: bool = _validate_only(),
            customer_id: str | None = _customer_id(),
            login_customer_id: str | None = _manager_id(),
        ) -> Any:
            events, wrong = [], []
            for number, conversion in enumerate(conversions):
                event, problems = _event(conversion, event_source)
                events.append(event)
                wrong += [f"conversions[{number}]: {problem}" for problem in problems]
            if wrong:
                raise ValueError(f"Nothing was sent. {_first(wrong)}")
            login = await _login(self, customer_id, login_customer_id)
            action = _id(login, "conversionActions", conversion_action_id)
            body: dict[str, Any] = {
                "destinations": [
                    {
                        "operatingAccount": _ads_account(login.customer),
                        "loginAccount": _ads_account(login.manager or login.customer),
                        "productDestinationId": action,
                    }
                ],
                "encoding": "HEX",
                "events": events,
            }
            if consent := _known(adUserData=ad_user_data_consent, adPersonalization=ad_personalization_consent):
                body["consent"] = consent
            if validate_only:
                body["validateOnly"] = True
            url = f"{_DATA_MANAGER}/events:ingest"
            answer = await _send(login, "POST", url, "the conversions", body=body, write=not validate_only)
            warnings = [
                f"{warning.get('field', '')}: {warning.get('description', '')}".strip(": ")
                for warning in answer.get("fieldWarnings") or []
            ]
            result = _known(
                customer_id=login.customer,
                conversion_action_id=action,
                received=len(events),
                request_id=None if validate_only else answer.get("requestId"),
                warnings=warnings[:_MAX_FAILURES],
            )
            if validate_only:
                return _done(True, result)
            return {**result, "note": "Google has them and has not matched them yet. Check the request in 30 minutes."}

        super().__init__(handler=_upload_conversions, **kwargs)


class GoogleAdsGetUploadStatus(_GoogleAdsTool):
    name: str = "google_ads_get_upload_status"
    description: str | None = (
        "Get how an upload of google_ads_upload_conversions went: whether Google finished, how many it took and why it "
        "left the others out. It takes some 30 minutes."
    )
    read_only: bool = True

    def __init__(self, **kwargs: Any) -> None:
        async def _get_upload_status(
            request_id: str = Field(..., min_length=1, description="request_id the upload answered with"),
        ) -> Any:
            login = await _login(self, needs_customer=False)
            url, params = f"{_DATA_MANAGER}/requestStatus:retrieve", {"requestId": request_id}
            answer = await _send(login, "GET", url, "the upload", params=params)

            def counts(status: dict[str, Any], info: str, field: str) -> list[dict[str, Any]]:
                return [
                    _known(
                        reason=str(count.get("reason", "")).removeprefix("PROCESSING_ERROR_REASON_"),
                        conversions=int(count.get("recordCount") or 0),
                        numbers=[int(number) for number in count.get("recordIndices") or []][:100],
                    )
                    for count in _dig(status, f"{info}.{field}") or []
                ]

            statuses = answer.get("requestStatusPerDestination") or []
            return {
                "uploads": [
                    _known(
                        customer_id=_dig(status, "destination.operatingAccount.accountId"),
                        conversion_action_id=_dig(status, "destination.productDestinationId"),
                        status=status.get("requestStatus"),
                        received=int(_dig(status, "eventsIngestionStatus.recordCount") or 0),
                        errors=counts(status, "errorInfo", "errorCounts"),
                        warnings=counts(status, "warningInfo", "warningCounts"),
                    )
                    for status in statuses
                ]
            }

        super().__init__(handler=_get_upload_status, **kwargs)
