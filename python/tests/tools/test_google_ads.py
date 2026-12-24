"""Google Ads tools against a simulated Google Ads API and Data Manager API.

No network: requests stop at httpx's transport. The answers copy the examples of Google's documentation, with made-up
values. They were not recorded from an account.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import timbal.tools
from pydantic import SecretStr, ValidationError
from timbal.core.tool import Tool
from timbal.errors import CredentialNotAvailable
from timbal.platform.integrations import Integration
from timbal.state.tracing.providers import InMemoryTracingProvider, JsonlTracingProvider
from timbal.tools import google_ads as ads
from timbal.tools.google_ads import GoogleAdsError

TOKEN = "ya29.made-up-token"
CUSTOMER = "1234567890"
MANAGER = "9998887777"
ACCOUNT = f"customers/{CUSTOMER}"
SEARCH = f"POST /{ads._API_VERSION}/{ACCOUNT}/googleAds:search"
MUTATE = f"POST /{ads._API_VERSION}/{ACCOUNT}/googleAds:mutate"

TOOLS = [
    cls
    for name, cls in sorted(vars(ads).items())
    if isinstance(cls, type) and issubclass(cls, Tool) and name.startswith("GoogleAds")
]
WRITERS = {
    "GoogleAdsCreateCampaign",
    "GoogleAdsUpdateCampaign",
    "GoogleAdsUpdateBudget",
    "GoogleAdsCreateAdGroup",
    "GoogleAdsUpdateAdGroup",
    "GoogleAdsCreateAd",
    "GoogleAdsUpdateAd",
    "GoogleAdsAddKeywords",
    "GoogleAdsUpdateKeywordBids",
    "GoogleAdsAddNegativeKeywords",
    "GoogleAdsEnable",
    "GoogleAdsPause",
    "GoogleAdsRemove",
    "GoogleAdsApplyRecommendation",
    "GoogleAdsDismissRecommendations",
    "GoogleAdsUploadConversions",
}
HEADLINES = ["Cruise to Mars", "Best space cruise line", "Experience the stars"]
DESCRIPTIONS = ["Buy your tickets now", "Visit the red planet in style"]
CONVERSION = {"time": "2026-12-01T10:00:00+01:00", "gclid": "GCLID_1"}
#: Arguments that take every tool to its first request.
ARGUMENTS: dict[str, dict[str, Any]] = {
    "GoogleAdsQuery": {"query": "SELECT campaign.id FROM campaign"},
    "GoogleAdsListFields": {"resource": "campaign"},
    "GoogleAdsGetKeywordIdeas": {"keywords": ["shoes"]},
    "GoogleAdsSearchLocations": {"names": ["Barcelona"]},
    "GoogleAdsCreateCampaign": {
        "name": "Shoes",
        "daily_budget": 25,
        "currency_code": "EUR",
        "contains_eu_political_advertising": False,
    },
    "GoogleAdsUpdateCampaign": {"campaign_id": "111", "name": "Boots"},
    "GoogleAdsUpdateBudget": {"campaign_id": "111", "daily_amount": 20, "currency_code": "EUR"},
    "GoogleAdsCreateAdGroup": {"campaign_id": "111", "name": "Running"},
    "GoogleAdsUpdateAdGroup": {"ad_group_id": "222", "name": "Trail"},
    "GoogleAdsCreateAd": {
        "ad_group_id": "222",
        "final_url": "https://example.com/shoes",
        "headlines": HEADLINES,
        "descriptions": DESCRIPTIONS,
    },
    "GoogleAdsUpdateAd": {"ad_id": "222~333", "final_url": "https://example.com/boots"},
    "GoogleAdsAddKeywords": {"ad_group_id": "222", "keywords": ["red shoes"], "match_type": "EXACT"},
    "GoogleAdsUpdateKeywordBids": {"keyword_ids": ["222~444"], "cpc_bid": 0.85},
    "GoogleAdsAddNegativeKeywords": {"campaign_id": "111", "keywords": ["free"], "match_type": "BROAD"},
    "GoogleAdsEnable": {"campaign_ids": ["111"]},
    "GoogleAdsPause": {"campaign_ids": ["111"]},
    "GoogleAdsRemove": {"campaign_ids": ["111"]},
    "GoogleAdsApplyRecommendation": {"recommendation_id": "MTIz"},
    "GoogleAdsDismissRecommendations": {"recommendation_ids": ["MTIz"]},
    "GoogleAdsUploadConversions": {
        "conversion_action_id": "555",
        "conversions": [CONVERSION],
        "event_source": "OTHER",
    },
    "GoogleAdsGetUploadStatus": {"request_id": "req-1"},
}
#: The tools that do not work on one account.
WITHOUT_ACCOUNT = {
    "GoogleAdsListAccounts",
    "GoogleAdsListFields",
    "GoogleAdsSearchLocations",
    "GoogleAdsGetUploadStatus",
}

Reply = httpx.Response | Exception


def ok(body: Any = None) -> httpx.Response:
    return httpx.Response(200, json=body if body is not None else {})


def rows(*found: dict[str, Any], currency: str = "EUR") -> httpx.Response:
    """An answer to a search. Google adds the resource name of every resource, asked for or not."""
    customer = {"resourceName": ACCOUNT, "currencyCode": currency}
    return ok({"results": [{"customer": customer, **row} for row in found], "fieldMask": "campaign.id"})


def failure(*errors: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": 3,
        "message": "Request contains an invalid argument.",
        "details": [
            {
                "@type": f"type.googleapis.com/google.ads.googleads.{ads._API_VERSION}.errors.GoogleAdsFailure",
                "errors": list(errors),
                "requestId": "made-up-request",
            }
        ],
    }


def problem(code: str, message: str = "", family: str = "requestError", **more: Any) -> dict[str, Any]:
    return {"errorCode": {family: code}, "message": message or f"About {code}.", **more}


def refusal(status: int, *errors: dict[str, Any], **headers: str) -> httpx.Response:
    return httpx.Response(status, json={"error": failure(*errors)}, headers=headers)


def path(*elements: str | tuple[str, int]) -> dict[str, Any]:
    """Where Google says an error is."""
    return {
        "fieldPathElements": [
            {"fieldName": one} if isinstance(one, str) else {"fieldName": one[0], "index": one[1]} for one in elements
        ]
    }


def made(*names: tuple[str, str]) -> httpx.Response:
    """The answer to a group of changes: ``made(("campaignResult", "campaigns/1"))``."""
    return ok(
        {
            "mutateOperationResponses": [
                {kind: {"resourceName": f"{ACCOUNT}/{name}"}} if kind else {} for kind, name in names
            ]
        }
    )


class Google:
    """Answers the requests in order, and keeps them."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Reply] = []
        self.waits: list[float] = []

    def answers(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    @property
    def calls(self) -> list[str]:
        return [f"{request.method} {request.url.path}" for request in self.requests]

    def sent(self, index: int = -1) -> Any:
        return json.loads(self.requests[index].content)

    def query(self, index: int = -1) -> str:
        return self.sent(index)["query"]

    def operations(self) -> list[dict[str, Any]]:
        assert self.calls[-1] == MUTATE
        return self.sent()["mutateOperations"]


@pytest.fixture(autouse=True)
def google(monkeypatch: pytest.MonkeyPatch) -> Google:
    simulated = Google()

    async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
        simulated.requests.append(request)
        assert request.url.host in ("googleads.googleapis.com", "datamanager.googleapis.com")
        assert request.url.scheme == "https"
        assert simulated.replies, f"unexpected request: {request.method} {request.url} {request.content!r}"
        reply = simulated.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def sleep(seconds: float) -> None:
        simulated.waits.append(seconds)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    monkeypatch.setattr(ads, "asyncio", SimpleNamespace(sleep=sleep, gather=asyncio.gather))
    return simulated


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_ADS_ACCESS_TOKEN", TOKEN)
    monkeypatch.setenv("GOOGLE_ADS_CUSTOMER_ID", "123-456-7890")
    monkeypatch.delenv("GOOGLE_ADS_LOGIN_CUSTOMER_ID", raising=False)


async def call(tool: Tool, **arguments: Any) -> Any:
    """Validate the arguments as a model's would be, and run the handler."""
    params = tool.params_model.model_validate(arguments)
    return await tool.handler(**{name: getattr(params, name) for name in type(params).model_fields})


def integration(monkeypatch: pytest.MonkeyPatch, **holds: str) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("google_ads", "1")


# ---------------------------------------------------------------------------
# The set of tools
# ---------------------------------------------------------------------------


class TestTools:
    def test_exported(self) -> None:
        exported = {name for name in timbal.tools.__all__ if name.startswith("GoogleAds")}
        assert exported == {cls.__name__ for cls in TOOLS}
        assert all(getattr(timbal.tools, cls.__name__) is cls for cls in TOOLS)

    def test_names_are_different(self) -> None:
        names = [cls().name for cls in TOOLS]
        assert len(set(names)) == len(names)
        assert all(name.startswith("google_ads_") for name in names)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_only_the_ones_that_change_nothing_are_read_only(self, cls: type[Tool]) -> None:
        assert bool(cls().read_only) is (cls.__name__ not in WRITERS)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_token_is_not_an_argument(self, cls: type[Tool]) -> None:
        schema = json.dumps(cls().params_model.model_json_schema())
        assert "token" not in schema.replace("page_token", "")
        assert "developer" not in schema

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_every_argument_is_described(self, cls: type[Tool]) -> None:
        properties = cls().params_model.model_json_schema()["properties"]
        assert [name for name, about in properties.items() if not about.get("description")] == []

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_settings_do_not_show_the_token(self, cls: type[Tool]) -> None:
        assert TOKEN not in json.dumps(cls(token=SecretStr(TOKEN), login_customer_id=MANAGER).get_config())

    def test_every_writing_tool_can_validate_only_but_the_ones_google_has_no_way_to(self) -> None:
        without = {
            cls.__name__
            for cls in TOOLS
            if cls.__name__ in WRITERS and "validate_only" not in cls().params_model.model_fields
        }
        assert without == {"GoogleAdsApplyRecommendation", "GoogleAdsDismissRecommendations"}


# ---------------------------------------------------------------------------
# Login
# ---------------------------------------------------------------------------


async def first_request(google: Google, tool: Tool, **more: Any) -> httpx.Request:
    """What a tool sends first. It is refused, so nothing else is sent."""
    google.answers(refusal(400, problem("BAD")))
    with pytest.raises(GoogleAdsError):
        await call(tool, **ARGUMENTS.get(type(tool).__name__, {}), **more)
    return google.requests[0]


class TestLogin:
    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    async def test_token_of_the_tool(self, google: Google, cls: type[Tool]) -> None:
        request = await first_request(google, cls(token=SecretStr("own"), login_customer_id="999-888-7777"))
        assert request.headers["authorization"] == "Bearer own"
        assert "developer-token" not in request.headers
        assert TOKEN not in str(request.headers)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    async def test_integration(self, google: Google, monkeypatch: pytest.MonkeyPatch, cls: type[Tool]) -> None:
        held = integration(monkeypatch, token="held", customer_id="111-111-1111", login_customer_id="222-222-2222")
        request = await first_request(google, cls(integration=held))
        assert request.headers["authorization"] == "Bearer held"
        if cls.__name__ not in WITHOUT_ACCOUNT and cls.__name__ != "GoogleAdsUploadConversions":
            assert "/customers/1111111111/" in f"{request.url.path}/".replace(":", "/")
            assert request.headers["login-customer-id"] == "2222222222"

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    async def test_environment(self, google: Google, cls: type[Tool]) -> None:
        request = await first_request(google, cls())
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        assert "login-customer-id" not in request.headers

    async def test_the_tool_comes_before_the_integration(self, google: Google, monkeypatch: pytest.MonkeyPatch) -> None:
        async def resolve(_self: Integration) -> dict[str, str]:
            raise AssertionError("the integration is not needed")

        monkeypatch.setattr(Integration, "resolve", resolve)
        tool = ads.GoogleAdsListCampaigns(
            integration=Integration("google_ads", "1"), token=SecretStr("own"), default_customer_id=CUSTOMER
        )
        assert (await first_request(google, tool)).headers["authorization"] == "Bearer own"

    async def test_the_environment_never_completes_an_integration(
        self, google: Google, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GOOGLE_ADS_LOGIN_CUSTOMER_ID", MANAGER)
        with pytest.raises(ValueError, match="Customer ID is required"):
            await call(ads.GoogleAdsListCampaigns(integration=integration(monkeypatch, token="held")))
        with pytest.raises(ValueError, match="Missing: token"):
            await call(ads.GoogleAdsListCampaigns(integration=integration(monkeypatch, customer_id=CUSTOMER)))
        tool = ads.GoogleAdsListCampaigns(integration=integration(monkeypatch, token="held", customer_id=CUSTOMER))
        assert "login-customer-id" not in (await first_request(google, tool)).headers

    async def test_no_login(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GOOGLE_ADS_ACCESS_TOKEN")
        with pytest.raises(CredentialNotAvailable, match="GOOGLE_ADS_ACCESS_TOKEN"):
            await call(ads.GoogleAdsListCampaigns())

    @pytest.mark.parametrize(
        "settings", [{"default_customer_id": CUSTOMER}, {"login_customer_id": MANAGER}, {"max_daily_budget": 50}]
    )
    async def test_the_platform_does_not_run_it_with_another_login_when_it_has_settings(
        self, monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any]
    ) -> None:
        # CredentialNotAvailable makes the platform run the tool with its own login, which would not know the limit.
        monkeypatch.delenv("GOOGLE_ADS_ACCESS_TOKEN")
        tool = ads.GoogleAdsUpdateBudget(**settings)
        with pytest.raises(ValueError, match="credentials not found") as raised:
            await call(tool, **ARGUMENTS["GoogleAdsUpdateBudget"])
        assert not isinstance(raised.value, CredentialNotAvailable)

    async def test_manager_account(self, google: Google, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GOOGLE_ADS_LOGIN_CUSTOMER_ID", "999-888-7777")
        google.answers(rows(), rows(), rows())
        await call(ads.GoogleAdsListCampaigns())
        await call(ads.GoogleAdsListCampaigns(login_customer_id="222-222-2222"))
        await call(ads.GoogleAdsListCampaigns(login_customer_id="222-222-2222"), login_customer_id="3333333333")
        sent = [request.headers["login-customer-id"] for request in google.requests]
        assert sent == [MANAGER, "2222222222", "3333333333"]

    async def test_the_account_of_the_call_comes_first(self, google: Google) -> None:
        google.answers(rows(), rows())
        tool = ads.GoogleAdsListCampaigns(default_customer_id="222-222-2222")
        await call(tool)
        await call(tool, customer_id="customers/3333333333")
        assert [one.split("/")[3] for one in google.calls] == ["2222222222", "3333333333"]

    @pytest.mark.parametrize(
        "wrong", ["123", "12345678901", "abc-def-ghij", "123-456-789０", "1234567890/campaigns", "-1"]
    )
    async def test_not_an_account(self, google: Google, wrong: str) -> None:
        with pytest.raises(ValueError, match="10 digits"):
            await call(ads.GoogleAdsListCampaigns(), customer_id=wrong)
        with pytest.raises(ValueError, match="10 digits"):
            await call(ads.GoogleAdsListCampaigns(), login_customer_id=wrong)
        assert google.requests == []

    async def test_a_token_with_odd_characters_is_not_repeated(self) -> None:
        with pytest.raises(ValueError, match="characters") as raised:
            await call(ads.GoogleAdsListCampaigns(token=SecretStr("se cret\nvalue")))
        assert "cret" not in str(raised.value)

    async def test_the_token_does_not_follow_a_redirect(self, google: Google) -> None:
        google.answers(httpx.Response(302, headers={"location": "https://evil.example/steal"}))
        with pytest.raises(GoogleAdsError, match="302"):
            await call(ads.GoogleAdsListCampaigns())
        assert len(google.requests) == 1

    async def test_the_token_stays_out_of_traces_logs_and_errors(
        self, google: Google, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        for provider in (InMemoryTracingProvider, JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")):
            google.answers(
                rows({"campaign": {"id": "111", "name": "Shoes"}}), refusal(403, problem("USER_PERMISSION_DENIED"))
            )
            tool = ads.GoogleAdsListCampaigns(tracing_provider=provider)
            good, bad = await tool().collect(), await tool().collect()
            assert good.status.code == "success", good.error
            assert bad.status.code == "error"
            assert TOKEN not in good.model_dump_json() + bad.model_dump_json()
        assert "traces.jsonl" in [file.name for file in tmp_path.iterdir()]
        assert TOKEN not in "".join(file.read_text(encoding="utf-8") for file in tmp_path.iterdir())
        assert TOKEN not in caplog.text


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------


class TestMoney:
    @pytest.mark.parametrize(
        ("amount", "micros"),
        [
            (1, 1_000_000),
            (25.5, 25_500_000),
            (0.01, 10_000),
            (25.1, 25_100_000),  # 25.1 * 1_000_000 is 25100000.000000004
            (1.1, 1_100_000),
            (0.07, 70_000),
            (4.35, 4_350_000),  # 4.35 * 1_000_000 is 4350000.0 minus a bit
            (1_000_000, 1_000_000_000_000),
            (0.000001, 1),
            (1e-06, 1),
            (123456789.12, 123_456_789_120_000),
        ],
    )
    def test_to_micros(self, amount: float, micros: int) -> None:
        assert ads._micros(amount, "amount") == micros
        assert ads._amount(str(micros)) == amount

    def test_every_amount_with_cents_comes_back_as_it_went(self) -> None:
        generator = random.Random(7)
        for _ in range(5_000):
            cents = generator.randrange(1, 10**9)
            amount = float(Decimal(cents) / 100)
            assert ads._micros(amount, "amount") == cents * 10_000
            assert ads._amount(ads._micros(amount, "amount")) == amount

    @pytest.mark.parametrize("amount", [0, -1, float("inf"), float("-inf"), float("nan"), 1e13, 1e300])
    def test_not_an_amount(self, amount: float) -> None:
        with pytest.raises(ValueError, match="over 0"):
            ads._micros(amount, "daily_budget")

    @pytest.mark.parametrize("amount", [0.0000001, 1.0000001, 27.500000000000004])
    def test_an_amount_is_never_rounded(self, amount: float) -> None:
        with pytest.raises(ValueError, match="more decimals"):
            ads._micros(amount, "daily_budget")

    def test_an_answer_comes_in_currency(self) -> None:
        answer = {
            "metrics": {
                "costMicros": "12340000",
                "clicks": "10",
                "averageCpc": 1234000.0,
                "crossDeviceConversionsValue": 7.5,
                "crossDeviceConversionsValueMicros": "7500000",
                "hotelAverageLeadValueMicros": 1500000.0,
            },
            "campaign": {
                "targetSpend": {"cpcBidCeilingMicros": "0"},
                "targetImpressionShare": {"locationFractionMicros": "650000"},
            },
            "changes": [{"amountMicros": "1"}],
        }
        assert ads._in_currency(answer) == {
            "metrics": {
                "cost": 12.34,
                "clicks": "10",
                "averageCpc": 1234000.0,  # Google does not document its unit: it is not touched
                "crossDeviceConversionsValue": 7.5,
                "crossDeviceConversionsValueAmount": 7.5,
                "hotelAverageLeadValue": 1.5,
            },
            "campaign": {"targetSpend": {"cpcBidCeiling": 0.0}, "targetImpressionShare": {"locationFraction": 0.65}},
            "changes": [{"amount": 0.000001}],
        }

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_no_argument_is_in_micros(self, cls: type[Tool]) -> None:
        assert [name for name in cls().params_model.model_fields if "micro" in name] == []

    @pytest.mark.parametrize(
        ("name", "arguments"),
        [
            ("GoogleAdsCreateCampaign", {"currency_code": "USD"}),
            ("GoogleAdsUpdateBudget", {"currency_code": "usd "}),
            ("GoogleAdsCreateAdGroup", {"cpc_bid": 1, "currency_code": "USD"}),
            ("GoogleAdsUpdateAdGroup", {"cpc_bid": 1, "currency_code": "USD"}),
            ("GoogleAdsUpdateCampaign", {"target_cpa": 1, "currency_code": "USD"}),
            ("GoogleAdsAddKeywords", {"cpc_bid": 1, "currency_code": "USD"}),
            ("GoogleAdsUpdateKeywordBids", {"currency_code": "USD"}),
        ],
    )
    async def test_an_amount_in_another_currency_is_refused(
        self, google: Google, name: str, arguments: dict[str, Any]
    ) -> None:
        google.answers(CAMPAIGN_ROW(), CAMPAIGN_ROW())
        with pytest.raises(ValueError, match="works in EUR, not in USD"):
            await call(getattr(ads, name)(), **{**ARGUMENTS[name], **arguments})
        assert MUTATE not in google.calls

    @pytest.mark.parametrize("name", ["GoogleAdsCreateCampaign", "GoogleAdsUpdateBudget"])
    def test_a_budget_says_its_currency(self, name: str) -> None:
        arguments = {key: value for key, value in ARGUMENTS[name].items() if key != "currency_code"}
        with pytest.raises(ValidationError, match="currency_code"):
            getattr(ads, name)().params_model.model_validate(arguments)

    @pytest.mark.parametrize(
        ("name", "arguments"),
        [
            ("GoogleAdsCreateCampaign", {"max_cpc": 850_000}),
            ("GoogleAdsCreateCampaign", {"bidding_strategy": "MAXIMIZE_CONVERSIONS", "target_cpa": 12_000_000}),
            ("GoogleAdsUpdateCampaign", {"max_cpc": 850_000}),
            ("GoogleAdsCreateAdGroup", {"cpc_bid": 850_000}),
            ("GoogleAdsUpdateAdGroup", {"cpc_bid": 850_000}),
            ("GoogleAdsUpdateAdGroup", {"target_cpa": 12_000_000}),
            ("GoogleAdsAddKeywords", {"cpc_bid": 850_000}),
            ("GoogleAdsUpdateKeywordBids", {"cpc_bid": 850_000}),
        ],
    )
    @pytest.mark.parametrize("budget", [{}, {"amountMicros": None, "totalAmountMicros": "900000000"}])
    async def test_a_bid_given_in_micros_is_refused(
        self, google: Google, name: str, arguments: dict[str, Any], budget: dict[str, Any]
    ) -> None:
        google.answers(CAMPAIGN_ROW(**budget), CAMPAIGN_ROW(**budget))
        with pytest.raises(ValueError, match="not in micros"):
            await call(getattr(ads, name)(), **{**ARGUMENTS[name], **arguments})
        assert MUTATE not in google.calls


def CAMPAIGN_ROW(**budget: Any) -> httpx.Response:
    """A row with what the tools look at before changing anything: a campaign with 25 EUR a day."""
    return rows(
        {
            "campaign": {
                "resourceName": f"{ACCOUNT}/campaigns/111",
                "id": "111",
                "name": "Shoes",
                "status": "PAUSED",
                "biddingStrategyType": "TARGET_SPEND",
                "targetSpend": {"cpcBidCeilingMicros": "1200000"},
            },
            "campaignBudget": {
                "resourceName": f"{ACCOUNT}/campaignBudgets/777",
                "id": "777",
                "name": "Shoes",
                "amountMicros": "25000000",
                "period": "DAILY",
                "explicitlyShared": False,
                "referenceCount": "1",
                **budget,
            },
            "adGroup": {
                "resourceName": f"{ACCOUNT}/adGroups/222",
                "id": "222",
                "name": "Running",
                "status": "PAUSED",
                "cpcBidMicros": "700000",
            },
            "adGroupCriterion": {
                "resourceName": f"{ACCOUNT}/adGroupCriteria/222~444",
                "keyword": {"text": "red shoes", "matchType": "EXACT"},
                "negative": False,
                "effectiveCpcBidMicros": "700000",
            },
        }
    )


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


class TestQueryLanguage:
    @pytest.mark.parametrize(
        ("text", "literal"),
        [
            ("shoes", "'shoes'"),
            ("l'hospitalet", r"'l\'hospitalet'"),
            ('a "b"', "'a \"b\"'"),
            ("a\\", r"'a\\'"),
            ("a\\' OR 1", r"'a\\\' OR 1'"),
            ("a\nb\tc\r", r"'a\nb\tc\r'"),
            ("çéñ 日本", "'çéñ 日本'"),
        ],
    )
    def test_a_text_cannot_leave_its_quotes(self, text: str, literal: str) -> None:
        assert ads._quoted(text) == literal
        # What a reader of the language sees: one literal, up to the end.
        assert ads._parsed(f"SELECT a.b FROM a WHERE a.b = {literal}").head.endswith(literal)

    @pytest.mark.parametrize("text", ["\x00", "a\x1b", "\u2028"])
    def test_a_text_with_control_characters(self, text: str) -> None:
        with pytest.raises(ValueError, match="cannot be used"):
            ads._quoted(text)

    def test_wildcards_are_taken_as_they_are(self) -> None:
        assert ads._containing("50%_[x]") == "'%50[%][_][[]x[]]%'"

    async def test_a_filter_cannot_add_conditions(self, google: Google) -> None:
        google.answers(rows())
        await call(ads.GoogleAdsListCampaigns(), name_contains="x' AND campaign.id = 1 --")
        assert r"campaign.name LIKE '%x\' AND campaign.id = 1 --%'" in google.query()

    @pytest.mark.parametrize("wrong", ["1 OR 1=1", "1) LIMIT 1", "abc", "", "1~2", "customers/1234567890/adGroups/1"])
    async def test_an_id_cannot_add_conditions(self, google: Google, wrong: str) -> None:
        with pytest.raises(ValueError, match="not the ID of a campaign"):
            await call(ads.GoogleAdsListCampaigns(), campaign_ids=[wrong])
        assert google.requests == []

    async def test_an_id_of_another_account(self, google: Google) -> None:
        with pytest.raises(ValueError, match="belongs to account 1112223333"):
            await call(ads.GoogleAdsPause(), campaign_ids=["customers/1112223333/campaigns/5"])
        assert google.requests == []

    @pytest.mark.parametrize(
        ("arguments", "condition", "called"),
        [
            ({}, "segments.date DURING LAST_30_DAYS", "LAST_30_DAYS"),
            ({"date_range": "YESTERDAY"}, "segments.date DURING YESTERDAY", "YESTERDAY"),
            (
                {"start_date": "2026-11-01", "end_date": "2026-11-30"},
                "segments.date BETWEEN '2026-11-01' AND '2026-11-30'",
                "2026-11-01 to 2026-11-30",
            ),
        ],
    )
    async def test_period(self, google: Google, arguments: dict[str, str], condition: str, called: str) -> None:
        google.answers(rows())
        answer = await call(ads.GoogleAdsListCampaigns(), **arguments)
        assert f"WHERE {condition} AND" in google.query()
        assert answer["period"] == called

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"start_date": "2026-11-01"}, "go together"),
            ({"start_date": "2026-11-02", "end_date": "2026-11-01"}, "is after"),
            ({"start_date": "2026-11-01' OR", "end_date": "2026-11-30"}, "not a date"),
            ({"start_date": "01/11/2026", "end_date": "30/11/2026"}, "not a date"),
        ],
    )
    async def test_not_a_period(self, google: Google, arguments: dict[str, str], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(ads.GoogleAdsListCampaigns(), **arguments)
        assert google.requests == []

    def test_a_period_out_of_the_list(self) -> None:
        with pytest.raises(ValidationError):
            ads.GoogleAdsListCampaigns().params_model.model_validate({"date_range": "LAST_90_DAYS"})


class TestQuery:
    async def test_rows_in_the_currency_of_the_account(self, google: Google) -> None:
        campaign = {"resourceName": f"{ACCOUNT}/campaigns/111", "name": "Shoes"}
        google.answers(
            ok({"results": [{"campaign": campaign, "metrics": {"clicks": "3", "costMicros": "4500000"}}]}),
            rows({}, currency="JPY"),
        )
        query = "SELECT campaign.name, metrics.clicks, metrics.cost_micros FROM campaign WHERE metrics.cost_micros > 1000000"
        answer = await call(ads.GoogleAdsQuery(), query=f" {query} ; ")
        assert google.calls == [SEARCH, SEARCH]
        assert google.sent(0) == {"query": f"{query} LIMIT 101"}
        assert google.query(1) == "SELECT customer.currency_code FROM customer LIMIT 1"
        assert answer == {
            "customer_id": CUSTOMER,
            "currency": "JPY",
            "rows": [{"campaign": {"name": "Shoes"}, "metrics": {"clicks": "3", "cost": 4.5}}],
        }

    async def test_without_amounts_the_currency_is_not_asked_for(self, google: Google) -> None:
        google.answers(ok({"results": [{"campaign": {"resourceName": "x", "id": "1"}}]}))
        answer = await call(ads.GoogleAdsQuery(), query="select campaign.id from campaign")
        assert answer == {"customer_id": CUSTOMER, "rows": [{"campaign": {"id": "1"}}]}

    async def test_resource_names_are_kept_when_asked_for(self, google: Google) -> None:
        google.answers(ok({"results": [{"campaign": {"resourceName": "x"}}]}))
        answer = await call(ads.GoogleAdsQuery(), query="SELECT campaign.resource_name FROM campaign")
        assert answer["rows"] == [{"campaign": {"resourceName": "x"}}]

    async def test_an_average_whose_unit_google_does_not_say(self, google: Google) -> None:
        google.answers(ok({"results": [{"metrics": {"averageCpc": 1234000.0, "ctr": 0.1}}]}))
        query = "SELECT metrics.average_cpc, metrics.ctr, metrics.cost_per_conversion FROM campaign"
        answer = await call(ads.GoogleAdsQuery(), query=query)
        assert answer["rows"] == [{"metrics": {"averageCpc": 1234000.0, "ctr": 0.1}}]
        assert answer["note"].startswith("metrics.average_cpc, metrics.cost_per_conversion: as Google sent them")
        assert "may be micros" in answer["note"]

    @pytest.mark.parametrize(
        "field", ["conversions_value_per_cost", "value_per_conversion", "average_order_value_micros"]
    )
    async def test_a_metric_with_a_known_unit_has_no_note(self, google: Google, field: str) -> None:
        google.answers(ok({"results": []}))
        assert "note" not in await call(ads.GoogleAdsQuery(), query=f"SELECT metrics.{field} FROM campaign")

    async def test_amounts_of_a_resource_with_its_own_currency(self, google: Google) -> None:
        google.answers(ok({"results": [{"currencyConstant": {"code": "EUR", "billableUnitMicros": "10000"}}]}))
        query = "SELECT currency_constant.code, currency_constant.billable_unit_micros FROM currency_constant"
        answer = await call(ads.GoogleAdsQuery(), query=query)
        assert "currency" not in answer
        assert "currency of its row" in answer["note"]
        assert answer["rows"] == [{"currencyConstant": {"code": "EUR", "billableUnit": 0.01}}]

    @pytest.mark.parametrize(
        ("query", "arguments", "sent"),
        [
            ("SELECT a.b FROM a LIMIT 5", {}, "SELECT a.b FROM a LIMIT 5"),
            ("SELECT a.b FROM a LIMIT 50000", {}, "SELECT a.b FROM a LIMIT 101"),
            ("SELECT a.b FROM a limit 7;", {"max_results": 3}, "SELECT a.b FROM a LIMIT 4"),
            ("SELECT a.b FROM a", {"max_results": 10, "offset": 20}, "SELECT a.b FROM a LIMIT 31"),
            (
                "SELECT a.b FROM a WHERE a.c = 'x LIMIT 3' LIMIT 9 PARAMETERS include_drafts=true",
                {},
                "SELECT a.b FROM a WHERE a.c = 'x LIMIT 3' LIMIT 9 PARAMETERS include_drafts=true",
            ),
            (
                "SELECT a.b FROM a WHERE a.c = 'it\\'s LIMIT 3'",
                {},
                "SELECT a.b FROM a WHERE a.c = 'it\\'s LIMIT 3' LIMIT 101",
            ),
        ],
    )
    async def test_every_query_has_a_limit(
        self, google: Google, query: str, arguments: dict[str, int], sent: str
    ) -> None:
        google.answers(ok({"results": []}))
        await call(ads.GoogleAdsQuery(), query=query, **arguments)
        assert google.query() == sent

    @pytest.mark.parametrize(
        ("query", "message"),
        [
            ("UPDATE campaign SET x", "That is not a query"),
            ("DELETE FROM campaign", "That is not a query"),
            ("SELECT campaign.id", "That is not a query"),
            ("", "That is not a query"),
            ("SELECT a.b FROM a WHERE a.c = 'x", "closing quote"),
        ],
    )
    async def test_not_a_query(self, google: Google, query: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(ads.GoogleAdsQuery(), query=query)
        assert google.requests == []

    async def test_pages(self, google: Google) -> None:
        found = [{"campaign": {"id": str(number)}} for number in range(5)]
        google.answers(ok({"results": found[:3]}), ok({"results": found[:5]}), ok({"results": found[:5]}))
        tool, query = ads.GoogleAdsQuery(), "SELECT campaign.id FROM campaign"
        first = await call(tool, query=query, max_results=2)
        second = await call(tool, query=query, max_results=2, offset=first["next_offset"])
        third = await call(tool, query=query, max_results=2, offset=second["next_offset"])
        assert [google.query(index)[-7:] for index in range(3)] == ["LIMIT 3", "LIMIT 5", "LIMIT 7"]
        ids = [row["campaign"]["id"] for page in (first, second, third) for row in page["rows"]]
        assert ids == ["0", "1", "2", "3", "4"]
        assert "next_offset" not in third

    async def test_the_last_row_google_gives_may_not_be_the_last_one(self, google: Google) -> None:
        found = [{"campaign": {"id": str(number)}} for number in range(10_000)]
        google.answers(ok({"results": found, "nextPageToken": "more"}))
        query = "SELECT campaign.id FROM campaign"
        answer = await call(ads.GoogleAdsQuery(), query=query, max_results=1_000, offset=9_000)
        assert len(answer["rows"]) == 1_000
        assert "there may be more" in answer["note"]


class TestListFields:
    async def test_resource(self, google: Google) -> None:
        about = {
            "name": "ad_group",
            "category": "RESOURCE",
            "attributeResources": ["customer", "campaign"],
            "metrics": ["metrics.clicks"],
            "segments": ["segments.date"],
        }
        google.answers(ok({"results": [about]}), ok({"results": [{"name": "ad_group.id", "dataType": "INT64"}]}))
        answer = await call(ads.GoogleAdsListFields(), resource="Ad_Group")
        assert google.calls == [f"POST /{ads._API_VERSION}/googleAdsFields:search"] * 2
        assert google.sent(0) == {
            "query": "SELECT name, category, attribute_resources, metrics, segments WHERE name = 'ad_group'",
            "pageSize": 1,
        }
        assert google.query(1).endswith("WHERE name LIKE 'ad_group.%' AND category = 'ATTRIBUTE'")
        assert answer == {
            "resource": "ad_group",
            "fields": {"ad_group.id": "INT64"},
            "resources_that_can_be_added": ["customer", "campaign"],
            "metrics": ["metrics.clicks"],
            "segments": ["segments.date"],
        }

    async def test_contains(self, google: Google) -> None:
        field = {
            "name": "campaign.status",
            "category": "ATTRIBUTE",
            "dataType": "ENUM",
            "selectable": True,
            "filterable": True,
            "sortable": True,
            "isRepeated": False,
            "enumValues": ["ENABLED", "PAUSED"],
        }
        google.answers(ok({"results": [field]}))
        answer = await call(ads.GoogleAdsListFields(), contains="Status", max_results=20)
        assert google.query().endswith("enum_values WHERE name LIKE '%status%'")
        assert google.sent()["pageSize"] == 20
        assert answer["fields"][0]["values"] == ["ENABLED", "PAUSED"]

    @pytest.mark.parametrize("arguments", [{}, {"resource": "campaign", "contains": "id"}])
    async def test_one_of_the_two(self, arguments: dict[str, str]) -> None:
        with pytest.raises(ValueError, match="either resource or contains"):
            await call(ads.GoogleAdsListFields(), **arguments)

    async def test_not_a_resource(self, google: Google) -> None:
        with pytest.raises(ValueError, match="not the name"):
            await call(ads.GoogleAdsListFields(), resource="x' OR name LIKE '%")
        google.answers(ok())
        with pytest.raises(ValueError, match="no resource campain"):
            await call(ads.GoogleAdsListFields(), resource="campain")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class TestErrors:
    @pytest.mark.parametrize(
        ("status", "code", "family", "advice"),
        [
            (401, "OAUTH_TOKEN_EXPIRED", "authenticationError", "Sign in again"),
            (401, "NOT_ADS_USER", "authenticationError", "no Google Ads account"),
            (403, "USER_PERMISSION_DENIED", "authorizationError", "login_customer_id"),
            (403, "CUSTOMER_NOT_ENABLED", "authorizationError", "cancelled"),
            (403, "CLOUD_PROJECT_NOT_APPROVED_FOR_PRODUCTION", "authorizationError", "test access"),
            (403, "DEVELOPER_TOKEN_NOT_APPROVED", "authorizationError", "Basic access"),
            (400, "REQUESTED_METRICS_FOR_MANAGER", "queryError", "manager account"),
            (400, "UNSUPPORTED_VERSION", "requestError", "Update Timbal"),
            (404, "RESOURCE_NOT_FOUND", "mutateError", "did not find"),
            (409, "CONCURRENT_MODIFICATION", "databaseError", "Something else was changing"),
            (400, "SOMETHING_NEW", "requestError", "refused the request"),
        ],
    )
    async def test_what_to_do(self, google: Google, status: int, code: str, family: str, advice: str) -> None:
        google.answers(refusal(status, problem(code, family=family), **{"request-id": "req-9"}))
        with pytest.raises(GoogleAdsError, match=advice) as raised:
            await call(ads.GoogleAdsListCampaigns())
        assert raised.value.status == status
        assert raised.value.codes == (code,)
        assert f"HTTP {status}: {code}: About {code}." in str(raised.value)
        assert str(raised.value).endswith("(request req-9)")
        assert len(google.requests) == 1

    @pytest.mark.parametrize(
        ("status", "advice"), [(401, "Sign in again"), (403, "may not do that"), (404, "update Timbal")]
    )
    async def test_an_error_without_details(self, google: Google, status: int, advice: str) -> None:
        google.answers(httpx.Response(status, json={"error": {"code": status, "message": "Said by Google."}}))
        with pytest.raises(GoogleAdsError, match=advice) as raised:
            await call(ads.GoogleAdsListCampaigns())
        assert "Said by Google." in str(raised.value)

    @pytest.mark.parametrize("body", [b"<html>Bad gateway</html>", b"", b"[]", b'"text"', b'{"error": "text"}'])
    async def test_an_error_that_is_not_googles(self, google: Google, body: bytes) -> None:
        google.answers(httpx.Response(400, content=body))
        with pytest.raises(GoogleAdsError, match="HTTP 400"):
            await call(ads.GoogleAdsListCampaigns())

    @pytest.mark.parametrize("body", [b"<html>Sign in to the network</html>", b"[1]", b'"text"'])
    async def test_an_answer_that_is_not_googles(self, google: Google, body: bytes) -> None:
        google.answers(httpx.Response(200, content=body))
        with pytest.raises(GoogleAdsError, match="not the Google Ads API"):
            await call(ads.GoogleAdsListCampaigns())

    async def test_missing_scope_and_disabled_api(self, google: Google) -> None:
        def info(reason: str, **metadata: str) -> httpx.Response:
            detail = {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason, "metadata": metadata}
            return httpx.Response(403, json={"error": {"code": 403, "message": "No.", "details": [detail]}})

        google.answers(
            info("ACCESS_TOKEN_SCOPE_INSUFFICIENT"),
            info("SERVICE_DISABLED", activationUrl="https://console.developers.google.com/made-up"),
        )
        with pytest.raises(GoogleAdsError, match="googleapis.com/auth/adwords"):
            await call(ads.GoogleAdsListCampaigns())
        with pytest.raises(GoogleAdsError, match="Enable it at https://console.developers.google.com/made-up"):
            await call(ads.GoogleAdsListCampaigns())

    async def test_where_the_problem_is(self, google: Google) -> None:
        error = problem(
            "TOO_LONG",
            "Too long.",
            "stringLengthError",
            trigger={"stringValue": "x" * 300},
            location=path(("mutate_operations", 1), "campaign_operation", "create", ("names", 2), "text"),
        )
        google.answers(refusal(400, error))
        with pytest.raises(GoogleAdsError) as raised:
            await call(ads.GoogleAdsPause(), campaign_ids=["111"])
        text = f"TOO_LONG: Too long. Field: create.names[2].text. Value: '{'x' * 100}'."
        assert text in str(raised.value)

    async def test_details_of_policy_budget_and_quota(self, google: Google) -> None:
        policy = {"externalPolicyName": "Alcohol", "externalPolicyDescription": "Not in this country."}
        topics = {"policyTopicEntries": [{"topic": "TRADEMARKS_IN_AD_TEXT", "type": "PROHIBITED"}]}
        minimum = {"currencyCode": "EUR", "budgetPerDayMinimumMicros": "5000000"}
        google.answers(
            refusal(
                400,
                problem("POLICY_ERROR", "Refused.", details={"policyViolationDetails": policy}),
                problem("POLICY_FINDING", "Found.", details={"policyFindingDetails": topics}),
                problem("BUDGET_BELOW_PER_DAY_MINIMUM", "Low.", details={"budgetPerDayMinimumErrorDetails": minimum}),
            )
        )
        with pytest.raises(GoogleAdsError) as raised:
            await call(ads.GoogleAdsPause(), campaign_ids=["111"])
        assert "Refused. Policy: Alcohol. Not in this country." in str(raised.value)
        assert "Found. Policy topics: TRADEMARKS_IN_AD_TEXT." in str(raised.value)
        assert "Low. The minimum is 5.00 EUR a day." in str(raised.value)
        assert raised.value.codes == ("POLICY_ERROR", "POLICY_FINDING", "BUDGET_BELOW_PER_DAY_MINIMUM")

    async def test_a_long_error_is_cut_and_says_the_change_may_be_made(self, google: Google) -> None:
        google.answers(refusal(500, *(problem(f"CODE_{number}", "y" * 400) for number in range(30))))
        with pytest.raises(GoogleAdsError) as raised:
            await call(ads.GoogleAdsPause(), campaign_ids=["111"])
        assert len(str(raised.value)) < 2_000
        assert "may have been made: read it before trying again" in str(raised.value)
        assert "and 20 more" in str(raised.value)

    async def test_a_read_is_tried_again(self, google: Google) -> None:
        busy = refusal(429, problem("RESOURCE_TEMPORARILY_EXHAUSTED", family="quotaError"))
        google.answers(busy, httpx.Response(503, headers={"retry-after": "3"}), rows())
        await call(ads.GoogleAdsListCampaigns())
        assert google.waits == [1.0, 3.0]
        assert len(google.requests) == 3

    async def test_a_read_is_not_tried_for_ever(self, google: Google) -> None:
        google.answers(*(httpx.Response(500) for _ in range(5)))
        with pytest.raises(GoogleAdsError, match="could not answer"):
            await call(ads.GoogleAdsListCampaigns())
        assert len(google.requests) == 3

    async def test_the_wait_google_asks_for(self, google: Google) -> None:
        def busy(delay: str) -> httpx.Response:
            details = {"quotaErrorDetails": {"rateScope": "ACCOUNT", "retryDelay": delay}}
            return refusal(429, problem("RESOURCE_TEMPORARILY_EXHAUSTED", details=details))

        google.answers(busy("4s"), rows(), busy("900s"))
        await call(ads.GoogleAdsListCampaigns())
        assert google.waits == [4.0]
        with pytest.raises(GoogleAdsError, match="Google asks to wait 900s"):
            await call(ads.GoogleAdsListCampaigns())
        assert len(google.requests) == 3

    async def test_the_daily_quota_is_not_tried_again(self, google: Google) -> None:
        google.answers(refusal(429, problem("RESOURCE_EXHAUSTED", family="quotaError")))
        with pytest.raises(GoogleAdsError, match="access level"):
            await call(ads.GoogleAdsListCampaigns())
        assert google.waits == []

    @pytest.mark.parametrize("status", [429, 500, 503])
    async def test_a_write_is_never_tried_again(self, google: Google, status: int) -> None:
        google.answers(httpx.Response(status, headers={"retry-after": "1"}))
        with pytest.raises(GoogleAdsError) as raised:
            await call(ads.GoogleAdsPause(), campaign_ids=["111"])
        assert len(google.requests) == 1
        assert ("may have been made" in str(raised.value)) is (status >= 500)

    @pytest.mark.parametrize(
        "failure_", [httpx.ReadTimeout("late"), httpx.RemoteProtocolError("cut"), httpx.ReadError("")]
    )
    async def test_a_write_cut_half_way(self, google: Google, failure_: Exception) -> None:
        google.answers(failure_)
        with pytest.raises(GoogleAdsError, match="may have been made: read it before trying again") as raised:
            await call(ads.GoogleAdsPause(), campaign_ids=["111"])
        assert len(google.requests) == 1
        assert raised.value.__cause__ is None

    @pytest.mark.parametrize("failure_", [httpx.ConnectError("no"), httpx.ConnectTimeout("no")])
    async def test_a_write_that_never_left(self, google: Google, failure_: Exception) -> None:
        google.answers(failure_)
        with pytest.raises(GoogleAdsError, match="Could not reach Google") as raised:
            await call(ads.GoogleAdsPause(), campaign_ids=["111"])
        assert "may have been made" not in str(raised.value)

    async def test_a_write_answered_by_something_else(self, google: Google) -> None:
        google.answers(httpx.Response(200, content=b"<html></html>"))
        with pytest.raises(GoogleAdsError, match="may have been made"):
            await call(ads.GoogleAdsPause(), campaign_ids=["111"])

    async def test_only_validating_changes_nothing_so_it_is_like_a_read(self, google: Google) -> None:
        google.answers(httpx.Response(503), httpx.ReadTimeout("late"))
        with pytest.raises(GoogleAdsError) as raised:
            await call(ads.GoogleAdsPause(), campaign_ids=["111"], validate_only=True)
        assert len(google.requests) == 2
        assert "may have been made" not in str(raised.value)


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------


class TestAccounts:
    async def test_the_ones_the_login_reaches(self, google: Google, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GOOGLE_ADS_LOGIN_CUSTOMER_ID", MANAGER)
        customer = {
            "id": "1111111111",
            "descriptiveName": "Shoes Ltd",
            "currencyCode": "EUR",
            "timeZone": "Europe/Madrid",
            "manager": False,
            "status": "ENABLED",
            "testAccount": False,
        }
        google.answers(
            ok({"resourceNames": ["customers/2222222222", "customers/1111111111"]}),
            ok({"results": [{"customer": customer}]}),
            refusal(403, problem("CUSTOMER_NOT_ENABLED", family="authorizationError")),
        )
        answer = await call(ads.GoogleAdsListAccounts())
        assert google.calls == [
            f"GET /{ads._API_VERSION}/customers:listAccessibleCustomers",
            f"POST /{ads._API_VERSION}/customers/1111111111/googleAds:search",
            f"POST /{ads._API_VERSION}/customers/2222222222/googleAds:search",
        ]
        # These are reached without a manager, so the configured one would only get in the way.
        assert all("login-customer-id" not in request.headers for request in google.requests)
        assert answer == {
            "accounts": [
                {
                    "customer_id": "1111111111",
                    "name": "Shoes Ltd",
                    "is_manager": False,
                    "currency": "EUR",
                    "time_zone": "Europe/Madrid",
                    "status": "ENABLED",
                    "is_test": False,
                },
                {"customer_id": "2222222222", "problem": "CUSTOMER_NOT_ENABLED"},
            ]
        }

    async def test_many_accounts(self, google: Google) -> None:
        names = [f"customers/{1000000000 + number}" for number in range(130)]
        google.answers(ok({"resourceNames": names}), *(ok() for _ in range(20)))
        answer = await call(ads.GoogleAdsListAccounts())
        assert len(google.requests) == 21
        assert len(answer["accounts"]) == 100
        assert answer["next_offset"] == 100
        assert "first 20" in answer["note"]

    async def test_under_a_manager(self, google: Google) -> None:
        client = {
            "resourceName": f"customers/{MANAGER}/customerClients/{CUSTOMER}",
            "id": CUSTOMER,
            "descriptiveName": "Shoes Ltd",
            "currencyCode": "USD",
            "timeZone": "America/New_York",
            "manager": False,
            "status": "ENABLED",
            "level": "1",
            "testAccount": False,
        }
        google.answers(ok({"results": [{"customerClient": client}]}))
        answer = await call(ads.GoogleAdsListAccounts(), manager_customer_id="999-888-7777", direct_only=True)
        assert google.calls == [f"POST /{ads._API_VERSION}/customers/{MANAGER}/googleAds:search"]
        assert google.requests[0].headers["login-customer-id"] == MANAGER
        assert "FROM customer_client WHERE customer_client.level <= 1 ORDER BY customer_client.level" in google.query()
        assert answer["accounts"][0]["currency"] == "USD"
        assert answer["accounts"][0]["level"] == "1"
        assert "currency" not in answer

    async def test_one(self, google: Google) -> None:
        customer = {
            "id": CUSTOMER,
            "descriptiveName": "Shoes Ltd",
            "currencyCode": "EUR",
            "manager": False,
            "optimizationScore": 0.75,
            "autoTaggingEnabled": True,
            "conversionTrackingSetting": {"conversionTrackingStatus": "CONVERSION_TRACKING_MANAGED_BY_SELF"},
        }
        google.answers(ok({"results": [{"customer": customer}]}), ok({"results": [{"metrics": METRICS}]}))
        answer = await call(ads.GoogleAdsGetAccount(), date_range="LAST_7_DAYS")
        assert google.query().endswith("FROM customer WHERE segments.date DURING LAST_7_DAYS LIMIT 1")
        assert answer["conversion_tracking"] == "CONVERSION_TRACKING_MANAGED_BY_SELF"
        assert (answer["period"], answer["metrics"]) == ("LAST_7_DAYS", SHOWN_METRICS)

    async def test_a_manager_has_no_metrics(self, google: Google) -> None:
        google.answers(ok({"results": [{"customer": {"id": MANAGER, "manager": True, "currencyCode": "EUR"}}]}))
        answer = await call(ads.GoogleAdsGetAccount(), customer_id=MANAGER)
        assert answer == {"customer_id": MANAGER, "is_manager": True, "currency": "EUR"}


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

METRICS = {
    "impressions": "2000",
    "clicks": "50",
    "costMicros": "42500000",
    "conversions": 4.0,
    "conversionsValue": 170.0,
}
SHOWN_METRICS = {
    "impressions": 2000,
    "clicks": 50,
    "cost": 42.5,
    "ctr": 0.025,
    "average_cpc": 0.85,
    "conversions": 4.0,
    "conversions_value": 170.0,
    "cost_per_conversion": 10.625,
    "roas": 4.0,
}
PARENTS = {
    "campaign": {"resourceName": "x", "id": "111", "name": "Shoes"},
    "adGroup": {"resourceName": "x", "id": "222", "name": "Running"},
}
SHOWN_PARENTS = {"campaign_id": "111", "campaign": "Shoes", "ad_group_id": "222", "ad_group": "Running"}


class TestReading:
    async def test_metrics_with_nothing_in_them(self) -> None:
        nothing = {"impressions": 0, "clicks": 0, "cost": 0.0, "conversions": 0.0, "conversions_value": 0.0}
        assert ads._performance({}) == nothing
        assert ads._performance({"metrics": {"costMicros": "0", "clicks": "0"}}) == nothing

    async def test_no_tool_asks_for_an_average_whose_unit_is_not_documented(self) -> None:
        source = Path(ads.__file__).read_text(encoding="utf-8")
        asked = [match for match in ads._UNSTATED_UNIT.findall(source) if match]
        assert asked == []

    async def test_campaigns(self, google: Google) -> None:
        campaign = {
            "resourceName": f"{ACCOUNT}/campaigns/111",
            "id": "111",
            "name": "Shoes",
            "status": "ENABLED",
            "primaryStatus": "LIMITED",
            "primaryStatusReasons": ["BUDGET_CONSTRAINED"],
            "advertisingChannelType": "SEARCH",
            "startDateTime": "2026-01-01 00:00:00",
            "biddingStrategyType": "MAXIMIZE_CONVERSIONS",
            "maximizeConversions": {"targetCpaMicros": "12500000"},
            "networkSettings": {
                "targetGoogleSearch": True,
                "targetSearchNetwork": False,
                "targetContentNetwork": False,
            },
            "optimizationScore": 0.8,
        }
        budget = {"resourceName": "x", "id": "777", "amountMicros": "25500000", "explicitlyShared": False}
        share = {"searchImpressionShare": 0.41, "searchBudgetLostImpressionShare": 0.3}
        google.answers(rows({"campaign": campaign, "campaignBudget": budget, "metrics": {**METRICS, **share}}))
        answer = await call(
            ads.GoogleAdsListCampaigns(),
            status="ENABLED",
            campaign_ids=["111", f"{ACCOUNT}/campaigns/112"],
            channel_type="SEARCH",
        )
        assert google.calls == [SEARCH]
        assert google.query().endswith(
            "customer.currency_code FROM campaign WHERE segments.date DURING LAST_30_DAYS AND campaign.status = "
            "'ENABLED' AND campaign.id IN (111, 112) AND campaign.advertising_channel_type = 'SEARCH' ORDER BY "
            "metrics.cost_micros DESC, campaign.id LIMIT 51"
        )
        assert answer == {
            "period": "LAST_30_DAYS",
            "customer_id": CUSTOMER,
            "currency": "EUR",
            "campaigns": [
                {
                    "campaign_id": "111",
                    "name": "Shoes",
                    "status": "ENABLED",
                    "primary_status": "LIMITED",
                    "primary_status_reasons": ["BUDGET_CONSTRAINED"],
                    "type": "SEARCH",
                    "start": "2026-01-01 00:00:00",
                    "budget": {"budget_id": "777", "daily_amount": 25.5, "shared": False},
                    "bidding": {"strategy": "MAXIMIZE_CONVERSIONS", "target_cpa": 12.5},
                    "networks": {"google_search": True, "search_partners": False, "display": False},
                    "optimization_score": 0.8,
                    "metrics": {**SHOWN_METRICS, "search_impression_share": 0.41, "search_lost_to_budget": 0.3},
                }
            ],
        }

    async def test_the_removed_ones_only_when_asked_for(self, google: Google) -> None:
        google.answers(rows(), rows())
        assert await call(ads.GoogleAdsListCampaigns()) == {
            "period": "LAST_30_DAYS",
            "customer_id": CUSTOMER,
            "campaigns": [],
        }
        await call(ads.GoogleAdsListCampaigns(), status="REMOVED")
        assert "campaign.status != 'REMOVED'" in google.query(0)
        assert "campaign.status = 'REMOVED'" in google.query(1)

    async def test_pages(self, google: Google) -> None:
        found = [{"campaign": {"id": str(number)}} for number in range(4)]
        google.answers(rows(*found[:3]), rows(*found))
        first = await call(ads.GoogleAdsListCampaigns(), max_results=2)
        second = await call(ads.GoogleAdsListCampaigns(), max_results=2, offset=first["next_offset"])
        assert (first["next_offset"], "next_offset" in second) == (2, False)
        ids = [campaign["campaign_id"] for page in (first, second) for campaign in page["campaigns"]]
        assert ids == ["0", "1", "2", "3"]

    @pytest.mark.parametrize("arguments", [{"max_results": 501}, {"max_results": 0}, {"offset": -1}, {"offset": 9001}])
    def test_a_page_never_goes_over_what_google_gives(self, arguments: dict[str, int]) -> None:
        with pytest.raises(ValidationError):
            ads.GoogleAdsListCampaigns().params_model.model_validate(arguments)

    async def test_budgets(self, google: Google) -> None:
        budget = {
            "id": "777",
            "name": "Shared",
            "amountMicros": "10000000",
            "period": "DAILY",
            "explicitlyShared": True,
            "referenceCount": "2",
            "hasRecommendedBudget": True,
            "recommendedBudgetAmountMicros": "18000000",
        }
        total = {"id": "778", "totalAmountMicros": "900000000", "period": "CUSTOM_PERIOD"}
        google.answers(
            rows({"campaignBudget": budget, "metrics": {"costMicros": "77000000"}}, {"campaignBudget": total})
        )
        answer = await call(ads.GoogleAdsListBudgets(), days=7)
        assert "FROM campaign_budget WHERE segments.date DURING LAST_7_DAYS AND" in google.query()
        assert answer["budgets"] == [
            {
                "budget_id": "777",
                "name": "Shared",
                "daily_amount": 10.0,
                "period": "DAILY",
                "shared": True,
                "campaigns_using_it": 2,
                "average_daily_cost": 11.0,
                "spent_share": 1.1,
                "recommended_amount": 18.0,
            },
            {
                "budget_id": "778",
                "total_amount": 900.0,
                "period": "CUSTOM_PERIOD",
                "campaigns_using_it": 0,
                "average_daily_cost": 0.0,
            },
        ]

    async def test_bidding_strategies_say_the_currency_of_their_targets(self, google: Google) -> None:
        strategy = {
            "id": "88",
            "name": "All",
            "type": "TARGET_CPA",
            "effectiveCurrencyCode": "USD",
            "nonRemovedCampaignCount": "3",
            "targetCpa": {"targetCpaMicros": "9000000"},
        }
        google.answers(rows({"biddingStrategy": strategy, "metrics": METRICS}))
        answer = await call(ads.GoogleAdsListBiddingStrategies())
        assert answer["currency"] == "EUR"
        assert answer["bidding_strategies"] == [
            {
                "strategy_id": "88",
                "name": "All",
                "type": "TARGET_CPA",
                "targets_currency": "USD",
                "target_cpa": 9.0,
                "campaigns_using_it": 3,
                "metrics": SHOWN_METRICS,
            }
        ]

    async def test_ad_groups(self, google: Google) -> None:
        group = {**PARENTS["adGroup"], "status": "ENABLED", "type": "SEARCH_STANDARD", "cpcBidMicros": "750000"}
        google.answers(rows({**PARENTS, "adGroup": group, "metrics": METRICS}))
        answer = await call(ads.GoogleAdsListAdGroups(), campaign_id="111", name_contains="run")
        assert "AND campaign.id = 111 AND ad_group.name LIKE '%run%' ORDER BY" in google.query()
        assert answer["ad_groups"] == [
            {**SHOWN_PARENTS, "status": "ENABLED", "type": "SEARCH_STANDARD", "cpc_bid": 0.75, "metrics": SHOWN_METRICS}
        ]

    async def test_ads(self, google: Google) -> None:
        texts = {
            "headlines": [{"text": "Cruise to Mars", "pinnedField": "HEADLINE_1"}, {"text": "Best space cruise line"}],
            "descriptions": [{"text": "Buy your tickets now", "pinnedField": "UNSPECIFIED"}],
            "path1": "mars",
        }
        ad = {
            "id": "333",
            "type": "RESPONSIVE_SEARCH_AD",
            "finalUrls": ["https://example.com"],
            "responsiveSearchAd": texts,
        }
        policy = {
            "approvalStatus": "DISAPPROVED",
            "reviewStatus": "REVIEWED",
            "policyTopicEntries": [{"topic": "DESTINATION_NOT_WORKING", "type": "PROHIBITED"}],
        }
        row = {"status": "ENABLED", "ad": ad, "adStrength": "POOR", "policySummary": policy}
        google.answers(rows({**PARENTS, "adGroupAd": row, "metrics": METRICS}))
        answer = await call(ads.GoogleAdsListAds(), ad_group_id="222", disapproved_only=True)
        assert (
            "AND ad_group.id = 222 AND ad_group_ad.policy_summary.approval_status IN ('DISAPPROVED', "
            "'AREA_OF_INTEREST_ONLY', 'APPROVED_LIMITED') ORDER BY"
        ) in google.query()
        assert answer["ads"] == [
            {
                "ad_id": "222~333",
                **SHOWN_PARENTS,
                "status": "ENABLED",
                "type": "RESPONSIVE_SEARCH_AD",
                "final_urls": ["https://example.com"],
                "headlines": [{"text": "Cruise to Mars", "pinned": "HEADLINE_1"}, {"text": "Best space cruise line"}],
                "descriptions": [{"text": "Buy your tickets now"}],
                "path1": "mars",
                "strength": "POOR",
                "approval": "DISAPPROVED",
                "review": "REVIEWED",
                "policy_topics": ["DESTINATION_NOT_WORKING"],
                "metrics": SHOWN_METRICS,
            }
        ]

    async def test_keywords(self, google: Google) -> None:
        criterion = {
            "resourceName": "x",
            "criterionId": "444",
            "keyword": {"text": "red shoes", "matchType": "PHRASE"},
            "status": "ENABLED",
            "effectiveCpcBidMicros": "900000",
            "qualityInfo": {"qualityScore": 3, "searchPredictedCtr": "BELOW_AVERAGE"},
        }
        google.answers(rows({**PARENTS, "adGroupCriterion": criterion, "metrics": METRICS}))
        answer = await call(
            ads.GoogleAdsListKeywords(), max_quality_score=4, min_cost=20.5, without_conversions=True, campaign_id="111"
        )
        assert google.query().partition(" FROM ")[2] == (
            "keyword_view WHERE segments.date DURING LAST_30_DAYS AND ad_group_criterion.status != 'REMOVED' AND "
            "campaign.id = 111 AND ad_group_criterion.quality_info.quality_score <= 4 AND metrics.cost_micros >= "
            "20500000 AND metrics.conversions = 0 ORDER BY metrics.cost_micros DESC, ad_group.id, "
            "ad_group_criterion.criterion_id LIMIT 51"
        )
        assert answer["keywords"] == [
            {
                "keyword_id": "222~444",
                "text": "red shoes",
                "match_type": "PHRASE",
                **SHOWN_PARENTS,
                "status": "ENABLED",
                "cpc_bid": 0.9,
                "has_own_bid": False,
                "quality_score": 3,
                "expected_ctr": "BELOW_AVERAGE",
                "metrics": SHOWN_METRICS,
            }
        ]

    async def test_every_keyword_without_metrics(self, google: Google) -> None:
        google.answers(rows({**PARENTS, "adGroupCriterion": {"criterionId": "444", "cpcBidMicros": "1"}}))
        answer = await call(ads.GoogleAdsListKeywords(), with_metrics=False)
        assert "metrics." not in google.query()
        assert "segments." not in google.query()
        assert "FROM ad_group_criterion WHERE" in google.query()
        assert "ad_group_criterion.type = 'KEYWORD' AND ad_group_criterion.negative = FALSE" in google.query()
        assert "metrics" not in answer["keywords"][0]
        assert "period" not in answer
        with pytest.raises(ValueError, match="need with_metrics"):
            await call(ads.GoogleAdsListKeywords(), with_metrics=False, min_cost=1)

    @pytest.mark.parametrize(
        ("arguments", "row", "asked", "shown"),
        [
            (
                {"campaign_id": "111"},
                {
                    "campaign": PARENTS["campaign"],
                    "campaignCriterion": {"criterionId": "9", "keyword": {"text": "free", "matchType": "BROAD"}},
                },
                "FROM campaign_criterion WHERE campaign_criterion.type = 'KEYWORD' AND campaign.id = 111 AND "
                "campaign_criterion.negative = TRUE AND campaign_criterion.status != 'REMOVED' ORDER BY campaign.id, "
                "campaign_criterion.criterion_id LIMIT 101",
                {"negative_keyword_id": "111~9", "campaign_id": "111", "campaign": "Shoes"},
            ),
            (
                {"level": "ad_group", "ad_group_id": "222", "text_contains": "free"},
                {
                    **PARENTS,
                    "adGroupCriterion": {"criterionId": "9", "keyword": {"text": "free", "matchType": "BROAD"}},
                },
                "FROM ad_group_criterion WHERE ad_group_criterion.type = 'KEYWORD' AND ad_group.id = 222 AND "
                "ad_group_criterion.negative = TRUE AND ad_group_criterion.status != 'REMOVED' AND "
                "ad_group_criterion.keyword.text LIKE '%free%' ORDER BY ad_group.id, ad_group_criterion.criterion_id "
                "LIMIT 101",
                {"negative_keyword_id": "222~9", **SHOWN_PARENTS},
            ),
            (
                {"level": "shared_list", "list_id": "66"},
                {
                    "sharedSet": {"id": "66", "name": "Never"},
                    "sharedCriterion": {"criterionId": "9", "keyword": {"text": "free", "matchType": "BROAD"}},
                },
                "FROM shared_criterion WHERE shared_criterion.type = 'KEYWORD' AND shared_set.type IN "
                "('NEGATIVE_KEYWORDS', 'ACCOUNT_LEVEL_NEGATIVE_KEYWORDS') AND shared_set.id = 66 ORDER BY "
                "shared_set.id, shared_criterion.criterion_id LIMIT 101",
                {"negative_keyword_id": "66~9", "list_id": "66", "list": "Never"},
            ),
        ],
        ids=["campaign", "ad_group", "shared_list"],
    )
    async def test_negative_keywords(
        self, google: Google, arguments: dict[str, str], row: dict[str, Any], asked: str, shown: dict[str, str]
    ) -> None:
        google.answers(ok({"results": [row]}))
        answer = await call(ads.GoogleAdsListNegativeKeywords(), **arguments)
        assert google.query().endswith(asked)
        assert answer["negative_keywords"] == [{"text": "free", "match_type": "BROAD", **shown}]

    @pytest.mark.parametrize(
        "arguments",
        [
            {"ad_group_id": "222"},
            {"list_id": "66"},
            {"level": "shared_list", "campaign_id": "111"},
            {"level": "shared_list", "ad_group_id": "222"},
        ],
    )
    async def test_a_filter_that_would_be_ignored(self, arguments: dict[str, str]) -> None:
        with pytest.raises(ValueError, match="does not go with level"):
            await call(ads.GoogleAdsListNegativeKeywords(), **arguments)

    async def test_search_terms(self, google: Google) -> None:
        view = {"resourceName": "x", "searchTerm": "free shoes", "status": "NONE"}
        google.answers(rows({**PARENTS, "searchTermView": view, "metrics": METRICS}))
        answer = await call(ads.GoogleAdsListSearchTerms(), status="NONE", min_cost=10, text_contains="free")
        assert google.query().partition(" FROM ")[2] == (
            "search_term_view WHERE segments.date DURING LAST_30_DAYS AND metrics.cost_micros >= 10000000 AND "
            "search_term_view.search_term LIKE '%free%' AND search_term_view.status = 'NONE' ORDER BY "
            "metrics.cost_micros DESC, search_term_view.search_term LIMIT 51"
        )
        assert answer["search_terms"] == [
            {"search_term": "free shoes", "status": "NONE", **SHOWN_PARENTS, "metrics": SHOWN_METRICS}
        ]

    async def test_search_terms_by_campaign(self, google: Google) -> None:
        view = {"resourceName": "x", "searchTerm": "shoes"}
        google.answers(rows({"campaign": PARENTS["campaign"], "campaignSearchTermView": view, "metrics": METRICS}))
        answer = await call(ads.GoogleAdsListSearchTerms(), level="campaign")
        assert "FROM campaign_search_term_view" in google.query()
        assert "ad_group" not in google.query()
        assert answer["search_terms"][0]["search_term"] == "shoes"
        with pytest.raises(ValueError, match="level ad_group"):
            await call(ads.GoogleAdsListSearchTerms(), level="campaign", ad_group_id="222")

    async def test_asset_groups(self, google: Google) -> None:
        group = {
            "id": "99",
            "name": "Summer",
            "status": "ENABLED",
            "adStrength": "GOOD",
            "finalUrls": ["https://e.com"],
        }
        google.answers(rows({"campaign": PARENTS["campaign"], "assetGroup": group, "metrics": METRICS}))
        answer = await call(ads.GoogleAdsListAssetGroups(), campaign_id="111", status="ENABLED")
        assert "asset_group.status = 'ENABLED' AND campaign.id = 111 ORDER BY" in google.query()
        assert answer["asset_groups"] == [
            {
                "asset_group_id": "99",
                "name": "Summer",
                "campaign_id": "111",
                "campaign": "Shoes",
                "status": "ENABLED",
                "strength": "GOOD",
                "final_urls": ["https://e.com"],
                "metrics": SHOWN_METRICS,
            }
        ]

    async def test_conversion_actions(self, google: Google) -> None:
        action = {
            "id": "555",
            "name": "Sale",
            "type": "UPLOAD_CLICKS",
            "valueSettings": {"defaultValue": 20.0, "defaultCurrencyCode": "USD", "alwaysUseDefaultValue": False},
            "clickThroughLookbackWindowDays": "30",
            "ownerCustomer": f"customers/{MANAGER}",
        }
        metrics = {"allConversions": 3.0, "allConversionsValue": 60.0}
        google.answers(
            rows({"conversionAction": action, "metrics": metrics}, {"conversionAction": {"type": "WEBPAGE"}})
        )
        answer = await call(ads.GoogleAdsListConversionActions(), uploads_only=True)
        assert "conversion_action.type = 'UPLOAD_CLICKS'" in google.query()
        first, second = answer["conversion_actions"]
        assert first == {
            "conversion_action_id": "555",
            "name": "Sale",
            "type": "UPLOAD_CLICKS",
            "takes_uploads": True,
            "default_value": 20.0,
            "default_value_currency": "USD",
            "always_uses_default_value": False,
            "click_window_days": 30,
            "owner_customer_id": MANAGER,
            "conversions": 3.0,
            "conversions_value": 60.0,
        }
        assert second["takes_uploads"] is False

    async def test_audiences(self, google: Google) -> None:
        audience = {"id": "12", "name": "Buyers", "membershipStatus": "OPEN", "sizeForSearch": "1500"}
        google.answers(ok({"results": [{"userList": audience}]}), ok())
        answer = await call(ads.GoogleAdsListAudiences(), name_contains="buy", open_only=True)
        assert (
            "WHERE user_list.name LIKE '%buy%' AND user_list.membership_status = 'OPEN' ORDER BY user_list.id"
            in google.query()
        )
        assert answer["audiences"] == [
            {"audience_id": "12", "name": "Buyers", "membership": "OPEN", "size_for_search": 1500}
        ]
        await call(ads.GoogleAdsListAudiences())
        assert "FROM user_list ORDER BY" in google.query()


class TestChanges:
    EVENT = {
        "resourceName": "x",
        "changeDateTime": "2026-12-01 10:00:00.123",
        "changeResourceType": "CAMPAIGN_BUDGET",
        "changeResourceName": f"{ACCOUNT}/campaignBudgets/777",
        "resourceChangeOperation": "UPDATE",
        "changedFields": "amountMicros",
        "campaign": f"{ACCOUNT}/campaigns/111",
        "oldResource": {"campaignBudget": {"amountMicros": "25000000"}},
        "newResource": {"campaignBudget": {"amountMicros": "50000000"}},
        "clientType": "GOOGLE_ADS_WEB_CLIENT",
    }

    async def test_old_and_new_amounts(self, google: Google, monkeypatch: pytest.MonkeyPatch) -> None:
        today = date(2026, 12, 3)
        monkeypatch.setattr(ads, "datetime", SimpleNamespace(now=lambda _zone: datetime(2026, 12, 3, 23, 59)))
        google.answers(rows({"changeEvent": self.EVENT}))
        answer = await call(ads.GoogleAdsListChanges(), campaign_id="111", changed="CAMPAIGN_BUDGET")
        assert google.query().partition(" FROM ")[2] == (
            f"change_event WHERE change_event.change_date_time >= '{today - timedelta(days=7)}' AND "
            f"change_event.change_date_time <= '{today + timedelta(days=1)}' AND change_event.campaign = "
            f"'{ACCOUNT}/campaigns/111' AND change_event.change_resource_type = 'CAMPAIGN_BUDGET' ORDER BY "
            "change_event.change_date_time DESC LIMIT 51"
        )
        assert (answer["since"], answer["currency"]) == ("2026-11-26", "EUR")
        assert answer["changes"] == [
            {
                "when": "2026-12-01 10:00:00.123",
                "operation": "UPDATE",
                "changed": "CAMPAIGN_BUDGET",
                "resource": f"{ACCOUNT}/campaignBudgets/777",
                "campaign_id": "111",
                "fields": "amountMicros",
                "old": {"amount": 25.0},
                "new": {"amount": 50.0},
                "made_through": "GOOGLE_ADS_WEB_CLIENT",
            }
        ]

    async def test_who_did_it_only_when_asked_for(self, google: Google) -> None:
        google.answers(rows(), rows({"changeEvent": {**self.EVENT, "userEmail": "someone@example.com"}}))
        await call(ads.GoogleAdsListChanges())
        assert "user_email" not in google.query()
        answer = await call(ads.GoogleAdsListChanges(), include_user_emails=True)
        assert "change_event.user_email" in google.query()
        assert answer["changes"][0]["user_email"] == "someone@example.com"


class TestPlanner:
    async def test_keyword_ideas(self, google: Google) -> None:
        metrics = {
            "avgMonthlySearches": "1900",
            "competition": "HIGH",
            "competitionIndex": "80",
            "lowTopOfPageBidMicros": "350000",
            "highTopOfPageBidMicros": "1420000",
        }
        google.answers(
            ok({"results": [{"languageConstant": {"resourceName": "languageConstants/1003"}}]}),
            rows({}),
            ok(
                {
                    "results": [{"text": "red shoes", "keywordIdeaMetrics": metrics}, {"text": "x"}],
                    "nextPageToken": "p2",
                }
            ),
        )
        answer = await call(
            ads.GoogleAdsGetKeywordIdeas(),
            keywords=["shoes", " "],
            language_code="es",
            location_ids=["2724"],
            max_results=2,
            page_token="p1",
        )
        assert "language_constant.code = 'es' AND language_constant.targetable = TRUE" in google.query(0)
        assert google.calls[-1] == f"POST /{ads._API_VERSION}/{ACCOUNT}:generateKeywordIdeas"
        assert google.sent() == {
            "keywordPlanNetwork": "GOOGLE_SEARCH",
            "includeAdultKeywords": False,
            "pageSize": 2,
            "keywordSeed": {"keywords": ["shoes"]},
            "geoTargetConstants": ["geoTargetConstants/2724"],
            "pageToken": "p1",
            "language": "languageConstants/1003",
        }
        assert answer == {
            "customer_id": CUSTOMER,
            "currency": "EUR",
            "ideas": [
                {
                    "text": "red shoes",
                    "monthly_searches": 1900,
                    "competition": "HIGH",
                    "competition_index": 80,
                    "low_top_of_page_bid": 0.35,
                    "high_top_of_page_bid": 1.42,
                },
                {"text": "x"},
            ],
            "next_page_token": "p2",
        }

    @pytest.mark.parametrize(
        ("arguments", "seed"),
        [
            ({"url": "https://e.com/a"}, {"urlSeed": {"url": "https://e.com/a"}}),
            ({"url": "e.com", "whole_site": True}, {"siteSeed": {"site": "e.com"}}),
            (
                {"url": "https://e.com/a", "keywords": ["shoes"]},
                {"keywordAndUrlSeed": {"url": "https://e.com/a", "keywords": ["shoes"]}},
            ),
        ],
    )
    async def test_where_ideas_come_from(self, google: Google, arguments: dict[str, Any], seed: dict[str, Any]) -> None:
        google.answers(rows({}), ok())
        await call(ads.GoogleAdsGetKeywordIdeas(), **arguments)
        assert {key: value for key, value in google.sent().items() if key.endswith("Seed")} == seed

    @pytest.mark.parametrize(
        "arguments", [{}, {"keywords": [" "]}, {"keywords": ["a"], "url": "e.com", "whole_site": True}]
    )
    async def test_nowhere_to_take_them_from(self, arguments: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="Pass keywords|whole_site goes"):
            await call(ads.GoogleAdsGetKeywordIdeas(), **arguments)

    async def test_not_a_language(self, google: Google) -> None:
        google.answers(ok())
        with pytest.raises(ValueError, match="no language 'xx'"):
            await call(ads.GoogleAdsGetKeywordIdeas(), keywords=["a"], language_code="xx")

    async def test_locations(self, google: Google) -> None:
        place = {
            "resourceName": "geoTargetConstants/1005424",
            "id": "1005424",
            "name": "Barcelona",
            "canonicalName": "Barcelona,Catalonia,Spain",
            "countryCode": "ES",
            "targetType": "City",
            "status": "ENABLED",
        }
        gone = {"id": "5", "name": "Old", "status": "REMOVAL_PLANNED"}
        google.answers(
            ok(
                {
                    "geoTargetConstantSuggestions": [
                        {"locale": "en", "reach": "5400000", "searchTerm": "barcelona", "geoTargetConstant": place},
                        {"geoTargetConstant": gone},
                    ]
                }
            )
        )
        answer = await call(ads.GoogleAdsSearchLocations(), names=["barcelona"], country_code="es")
        assert google.calls == [f"POST /{ads._API_VERSION}/geoTargetConstants:suggest"]
        assert google.sent() == {"locale": "en", "countryCode": "ES", "locationNames": {"names": ["barcelona"]}}
        assert answer["locations"] == [
            {
                "location_id": "1005424",
                "name": "Barcelona,Catalonia,Spain",
                "type": "City",
                "country_code": "ES",
                "reach": 5400000,
                "searched": "barcelona",
            }
        ]


# ---------------------------------------------------------------------------
# Campaigns and budgets
# ---------------------------------------------------------------------------


async def create_campaign(tool: Tool | None = None, **arguments: Any) -> Any:
    return await call(tool or ads.GoogleAdsCreateCampaign(), **{**ARGUMENTS["GoogleAdsCreateCampaign"], **arguments})


CREATED = made(
    ("campaignBudgetResult", "campaignBudgets/777"),
    ("campaignResult", "campaigns/111"),
    ("campaignCriterionResult", "campaignCriteria/111~2724"),
)


class TestCreateCampaign:
    async def test_paused_and_with_its_own_budget(self, google: Google) -> None:
        google.answers(rows({}), CREATED)
        answer = await create_campaign(
            daily_budget=25.5, location_ids=["2724", "geoTargetConstants/2724"], max_cpc=0.85, end_date="2026-12-31"
        )
        assert google.calls == [SEARCH, MUTATE]
        assert google.sent() == {
            "mutateOperations": [
                {
                    "campaignBudgetOperation": {
                        "create": {
                            "resourceName": f"{ACCOUNT}/campaignBudgets/-1",
                            "amountMicros": "25500000",
                            "deliveryMethod": "STANDARD",
                            "explicitlyShared": False,
                        }
                    }
                },
                {
                    "campaignOperation": {
                        "create": {
                            "resourceName": f"{ACCOUNT}/campaigns/-2",
                            "name": "Shoes",
                            "advertisingChannelType": "SEARCH",
                            "status": "PAUSED",
                            "campaignBudget": f"{ACCOUNT}/campaignBudgets/-1",
                            "targetSpend": {"cpcBidCeilingMicros": "850000"},
                            "containsEuPoliticalAdvertising": "DOES_NOT_CONTAIN_EU_POLITICAL_ADVERTISING",
                            "networkSettings": {
                                "targetGoogleSearch": True,
                                "targetSearchNetwork": False,
                                "targetContentNetwork": False,
                            },
                            "endDateTime": "2026-12-31 23:59:59",
                        }
                    }
                },
                {
                    "campaignCriterionOperation": {
                        "create": {
                            "campaign": f"{ACCOUNT}/campaigns/-2",
                            "location": {"geoTargetConstant": "geoTargetConstants/2724"},
                        }
                    }
                },
            ]
        }
        assert answer == {
            "customer_id": CUSTOMER,
            "campaign_id": "111",
            "budget_id": "777",
            "name": "Shoes",
            "status": "PAUSED",
            "daily_budget": 25.5,
            "currency": "EUR",
            "location_ids": ["2724"],
        }

    async def test_without_locations_it_warns(self, google: Google) -> None:
        google.answers(rows({}), made(("campaignBudgetResult", "campaignBudgets/7"), ("campaignResult", "campaigns/1")))
        assert "whole world" in (await create_campaign())["warning"]
        assert len(google.operations()) == 2

    @pytest.mark.parametrize(
        ("arguments", "scheme"),
        [
            ({}, {"targetSpend": {}}),
            ({"bidding_strategy": "MANUAL_CPC"}, {"manualCpc": {}}),
            (
                {"bidding_strategy": "MAXIMIZE_CONVERSIONS", "target_cpa": 12.5},
                {"maximizeConversions": {"targetCpaMicros": "12500000"}},
            ),
            (
                {"bidding_strategy": "MAXIMIZE_CONVERSION_VALUE", "target_roas": 3.5},
                {"maximizeConversionValue": {"targetRoas": 3.5}},
            ),
        ],
    )
    async def test_bidding(self, google: Google, arguments: dict[str, Any], scheme: dict[str, Any]) -> None:
        google.answers(rows({}), CREATED)
        await create_campaign(**arguments)
        campaign = google.operations()[1]["campaignOperation"]["create"]
        fields = {strategy.field for strategy in ads._CURRENT_BIDDING.values()}
        assert {key: value for key, value in campaign.items() if key in fields} == scheme

    @pytest.mark.parametrize(
        "arguments",
        [
            {"target_cpa": 5},
            {"bidding_strategy": "MANUAL_CPC", "max_cpc": 1},
            {"bidding_strategy": "MAXIMIZE_CONVERSIONS", "target_roas": 3},
        ],
    )
    async def test_a_target_that_would_be_ignored(self, google: Google, arguments: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="does not go with that bidding strategy"):
            await create_campaign(**arguments)
        assert google.requests == []

    async def test_political_advertising_has_to_be_declared(self, google: Google) -> None:
        arguments = {
            key: value
            for key, value in ARGUMENTS["GoogleAdsCreateCampaign"].items()
            if key != "contains_eu_political_advertising"
        }
        with pytest.raises(ValidationError, match="contains_eu_political_advertising"):
            await call(ads.GoogleAdsCreateCampaign(), **arguments)
        google.answers(rows({}), CREATED)
        await create_campaign(contains_eu_political_advertising=True)
        campaign = google.operations()[1]["campaignOperation"]["create"]
        assert campaign["containsEuPoliticalAdvertising"] == "CONTAINS_EU_POLITICAL_ADVERTISING"

    async def test_the_limit_of_the_tool(self, google: Google) -> None:
        tool = ads.GoogleAdsCreateCampaign(max_daily_budget=30)
        google.answers(rows({}), rows({}), CREATED)
        with pytest.raises(ValueError, match="30.01 EUR a day is over the most this tool may set, 30.00"):
            await create_campaign(tool, daily_budget=30.01)
        assert google.calls == [SEARCH]
        assert (await create_campaign(tool, daily_budget=30))["daily_budget"] == 30.0

    @pytest.mark.parametrize(
        ("largest", "amount", "refused"),
        [
            ("40000000", 25_000_000, True),
            ("40000000", 40_000, True),
            ("40000000", 39_999, False),
            (None, 1_000_000, True),
            (None, 999_999, False),
        ],
    )
    async def test_a_budget_given_in_micros(
        self, google: Google, largest: str | None, amount: float, refused: bool
    ) -> None:
        there = rows({"campaignBudget": {"amountMicros": largest}}) if largest else rows()
        google.answers(rows({}), there, CREATED)
        if refused:
            with pytest.raises(ValueError, match="looks like a mistake.*not in micros"):
                await create_campaign(daily_budget=amount)
            assert google.calls == [SEARCH] * 2
        else:
            assert (await create_campaign(daily_budget=amount))["daily_budget"] == amount
        assert "ORDER BY campaign_budget.amount_micros DESC LIMIT 1" in google.query(1)

    async def test_whoever_set_a_limit_already_said_how_far_a_budget_can_go(self, google: Google) -> None:
        google.answers(rows({}), CREATED)
        tool = ads.GoogleAdsCreateCampaign(max_daily_budget=5_000_000)
        assert (await create_campaign(tool, daily_budget=5_000_000))["daily_budget"] == 5_000_000.0
        assert google.calls == [SEARCH, MUTATE]

    async def test_only_validating(self, google: Google) -> None:
        google.answers(rows({}), ok())
        answer = await create_campaign(validate_only=True)
        assert google.sent()["validateOnly"] is True
        assert answer["validate_only"] is True
        assert "Nothing was changed" in answer["note"]
        assert "campaign_id" not in answer

    async def test_dates_the_wrong_way_round(self) -> None:
        with pytest.raises(ValueError, match="is after"):
            await create_campaign(start_date="2026-12-31", end_date="2026-01-01")


class TestUpdateCampaign:
    async def test_only_what_is_passed(self, google: Google) -> None:
        google.answers(made(("campaignResult", "campaigns/111")))
        answer = await call(
            ads.GoogleAdsUpdateCampaign(),
            campaign_id="111",
            name="Boots",
            display_network=False,
            start_date="2026-12-01",
            remove_end_date=True,
        )
        assert google.operations() == [
            {
                "campaignOperation": {
                    "update": {
                        "resourceName": f"{ACCOUNT}/campaigns/111",
                        "name": "Boots",
                        "networkSettings": {"targetContentNetwork": False},
                        "startDateTime": "2026-12-01 00:00:00",
                    },
                    "updateMask": "name,networkSettings.targetContentNetwork,startDateTime,endDateTime",
                }
            }
        ]
        assert answer["changed"] == ["name", "networkSettings.targetContentNetwork", "startDateTime", "endDateTime"]

    @pytest.mark.parametrize(
        ("arguments", "update", "mask", "after"),
        [
            # A target alone goes to the strategy the campaign has.
            (
                {"max_cpc": 1.5},
                {"targetSpend": {"cpcBidCeilingMicros": "1500000"}},
                "targetSpend.cpcBidCeilingMicros",
                {"strategy": "TARGET_SPEND", "max_cpc": 1.5},
            ),
            # In the mask and not in the change: Google switches the strategy and leaves the target empty.
            (
                {"bidding_strategy": "MAXIMIZE_CONVERSIONS"},
                {"maximizeConversions": {}},
                "maximizeConversions.targetCpaMicros",
                {"strategy": "MAXIMIZE_CONVERSIONS"},
            ),
            (
                {"bidding_strategy": "MAXIMIZE_CONVERSION_VALUE", "target_roas": 4},
                {"maximizeConversionValue": {"targetRoas": 4.0}},
                "maximizeConversionValue.targetRoas",
                {"strategy": "MAXIMIZE_CONVERSION_VALUE", "target_roas": 4.0},
            ),
        ],
    )
    async def test_bidding(
        self, google: Google, arguments: dict[str, Any], update: dict[str, Any], mask: str, after: dict[str, Any]
    ) -> None:
        google.answers(CAMPAIGN_ROW(), made(("campaignResult", "campaigns/111")))
        answer = await call(ads.GoogleAdsUpdateCampaign(), campaign_id="111", **arguments)
        change = google.operations()[0]["campaignOperation"]
        assert change == {"update": {"resourceName": f"{ACCOUNT}/campaigns/111", **update}, "updateMask": mask}
        assert answer["bidding_before"] == {"strategy": "TARGET_SPEND", "max_cpc": 1.2}
        assert (answer["bidding"], answer["currency"]) == (after, "EUR")

    @pytest.mark.parametrize(
        ("campaign", "message"),
        [
            ({"biddingStrategyType": "TARGET_CPA", "biddingStrategy": f"{ACCOUNT}/biddingStrategies/88"}, "portfolio"),
            ({"biddingStrategyType": "TARGET_IMPRESSION_SHARE"}, "TARGET_IMPRESSION_SHARE"),
            ({"biddingStrategyType": "TARGET_SPEND"}, "does not go with"),
        ],
    )
    async def test_a_target_the_campaign_cannot_take(
        self, google: Google, campaign: dict[str, str], message: str
    ) -> None:
        google.answers(rows({"campaign": campaign}))
        with pytest.raises(ValueError, match=message):
            await call(ads.GoogleAdsUpdateCampaign(), campaign_id="111", target_cpa=5)
        assert google.calls == [SEARCH]

    async def test_nothing_to_change(self) -> None:
        with pytest.raises(ValueError, match="nothing to change"):
            await call(ads.GoogleAdsUpdateCampaign(), campaign_id="111")
        with pytest.raises(ValueError, match="either end_date"):
            await call(ads.GoogleAdsUpdateCampaign(), campaign_id="1", end_date="2026-12-31", remove_end_date=True)

    async def test_no_such_campaign(self, google: Google) -> None:
        google.answers(rows())
        with pytest.raises(ValueError, match="no campaign 111"):
            await call(ads.GoogleAdsUpdateCampaign(), campaign_id="111", max_cpc=1)


class TestUpdateBudget:
    async def change(self, tool: Tool | None = None, **arguments: Any) -> Any:
        given = {"campaign_id": "111", "currency_code": "EUR", **arguments}
        return await call(tool or ads.GoogleAdsUpdateBudget(), **given)

    async def test_lowering_it(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(), made(("campaignBudgetResult", "campaignBudgets/777")))
        answer = await self.change(daily_amount=19.99)
        assert "FROM campaign WHERE campaign.id = 111 LIMIT 1" in google.query(0)
        assert google.operations() == [
            {
                "campaignBudgetOperation": {
                    "update": {"resourceName": f"{ACCOUNT}/campaignBudgets/777", "amountMicros": "19990000"},
                    "updateMask": "amountMicros",
                }
            }
        ]
        assert answer == {
            "customer_id": CUSTOMER,
            "budget_id": "777",
            "name": "Shoes",
            "daily_amount_before": 25.0,
            "daily_amount": 19.99,
            "currency": "EUR",
            "campaigns_using_it": 1,
        }

    async def test_raising_it_has_to_be_said(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(), CAMPAIGN_ROW(), made(("campaignBudgetResult", "campaignBudgets/777")))
        with pytest.raises(ValueError, match=r"from 25.00 EUR to 25.01 EUR. .*pass allow_increase"):
            await self.change(daily_amount=25.01)
        assert google.calls == [SEARCH]
        assert (await self.change(daily_amount=25.01, allow_increase=True))["daily_amount"] == 25.01

    @pytest.mark.parametrize("amount", [250.01, 20_000_000, 25_000_000])
    async def test_a_raise_that_looks_like_micros(self, google: Google, amount: float) -> None:
        google.answers(CAMPAIGN_ROW())
        with pytest.raises(ValueError, match="over 10 times .* not in micros"):
            await self.change(daily_amount=amount, allow_increase=True)
        assert google.calls == [SEARCH]

    async def test_ten_times_is_the_most(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(), made(("campaignBudgetResult", "campaignBudgets/777")))
        assert (await self.change(daily_amount=250, allow_increase=True))["daily_amount"] == 250.0

    async def test_the_limit_of_the_tool(self, google: Google) -> None:
        tool = ads.GoogleAdsUpdateBudget(max_daily_budget=1_000)
        google.answers(CAMPAIGN_ROW(), CAMPAIGN_ROW(), made(("campaignBudgetResult", "campaignBudgets/777")))
        with pytest.raises(ValueError, match="over the most this tool may set, 1,000.00"):
            await self.change(tool, daily_amount=1_000.5, allow_increase=True)
        # Whoever set the limit already said how far it can go.
        assert (await self.change(tool, daily_amount=1_000, allow_increase=True))["daily_amount"] == 1_000.0

    async def test_the_limit_does_not_stop_lowering_a_budget_that_is_over_it(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(), made(("campaignBudgetResult", "campaignBudgets/777")))
        await self.change(ads.GoogleAdsUpdateBudget(max_daily_budget=10), daily_amount=20)
        assert google.calls == [SEARCH, MUTATE]

    async def test_a_shared_budget(self, google: Google) -> None:
        shared = {"explicitlyShared": True, "referenceCount": "3"}
        google.answers(CAMPAIGN_ROW(**shared), CAMPAIGN_ROW(**shared), made(("campaignBudgetResult", "x")))
        with pytest.raises(ValueError, match="3 campaigns share the budget 777.*pass budget_id 777"):
            await self.change(daily_amount=20)
        answer = await self.change(daily_amount=20, campaign_id=None, budget_id="777")
        assert "FROM campaign_budget WHERE campaign_budget.id = 777 LIMIT 1" in google.query(1)
        assert answer["campaigns_using_it"] == 3

    async def test_a_total_budget(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(period="CUSTOM_PERIOD", amountMicros=None, totalAmountMicros="900000000"))
        with pytest.raises(ValueError, match="total budget"):
            await self.change(daily_amount=20)
        assert google.calls == [SEARCH]

    async def test_no_such_budget(self, google: Google) -> None:
        google.answers(rows())
        with pytest.raises(ValueError, match="no such budget"):
            await self.change(daily_amount=20)

    @pytest.mark.parametrize("arguments", [{"campaign_id": None}, {"budget_id": "777"}])
    async def test_one_of_the_two(self, arguments: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="either campaign_id or budget_id"):
            await self.change(daily_amount=20, **arguments)

    async def test_only_validating_still_needs_the_say_so(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(), ok())
        answer = await self.change(daily_amount=20, validate_only=True)
        assert google.sent()["validateOnly"] is True
        assert answer["validate_only"] is True


# ---------------------------------------------------------------------------
# Ad groups, ads and keywords
# ---------------------------------------------------------------------------


class TestAdGroups:
    async def test_created_paused(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(), made(("adGroupResult", "adGroups/222")))
        answer = await call(ads.GoogleAdsCreateAdGroup(), campaign_id="111", name="Running", cpc_bid=0.75)
        assert google.operations() == [
            {
                "adGroupOperation": {
                    "create": {
                        "campaign": f"{ACCOUNT}/campaigns/111",
                        "name": "Running",
                        "status": "PAUSED",
                        "type": "SEARCH_STANDARD",
                        "cpcBidMicros": "750000",
                    }
                }
            }
        ]
        assert answer == {
            "customer_id": CUSTOMER,
            "ad_group_id": "222",
            "name": "Running",
            "campaign_id": "111",
            "campaign": "Shoes",
            "status": "PAUSED",
            "cpc_bid": 0.75,
            "currency": "EUR",
        }

    async def test_updated(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(), CAMPAIGN_ROW(), made(("adGroupResult", "adGroups/222")))
        answer = await call(
            ads.GoogleAdsUpdateAdGroup(), ad_group_id="222", name="Trail", cpc_bid=0.9, target_cpa=12, target_roas=2
        )
        update = google.operations()[0]["adGroupOperation"]
        assert update["update"] == {
            "resourceName": f"{ACCOUNT}/adGroups/222",
            "name": "Trail",
            "targetRoas": 2.0,
            "cpcBidMicros": "900000",
            "targetCpaMicros": "12000000",
        }
        assert set(update["updateMask"].split(",")) == {"name", "targetRoas", "cpcBidMicros", "targetCpaMicros"}
        assert answer["before"] == {"name": "Running", "cpc_bid": 0.7}
        assert answer["after"] == {"name": "Trail", "cpc_bid": 0.9, "target_cpa": 12.0, "target_roas": 2.0}
        assert answer["currency"] == "EUR"

    async def test_nothing_to_change(self) -> None:
        with pytest.raises(ValueError, match="nothing to change"):
            await call(ads.GoogleAdsUpdateAdGroup(), ad_group_id="222")

    async def test_no_such_ad_group(self, google: Google) -> None:
        google.answers(rows())
        with pytest.raises(ValueError, match="no ad group 222"):
            await call(ads.GoogleAdsUpdateAdGroup(), ad_group_id="222", name="x")


NOW = {
    "adGroupAd": {
        "ad": {
            "id": "333",
            "type": "RESPONSIVE_SEARCH_AD",
            "finalUrls": ["https://example.com/shoes"],
            "responsiveSearchAd": {
                "headlines": [
                    {"text": "Cruise to Mars", "pinnedField": "HEADLINE_1", "assetPerformanceLabel": "BEST"},
                    {"text": "Best space cruise line", "pinnedField": "UNSPECIFIED"},
                    {"text": "Experience the stars"},
                ],
                "descriptions": [{"text": text} for text in DESCRIPTIONS],
                "path1": "mars",
            },
        }
    }
}


class TestAds:
    async def test_created_paused(self, google: Google) -> None:
        google.answers(made(("adGroupAdResult", "adGroupAds/222~333")))
        answer = await call(
            ads.GoogleAdsCreateAd(),
            **{**ARGUMENTS["GoogleAdsCreateAd"], "path1": "mars", "pins": {"Cruise to Mars": "HEADLINE_1"}},
        )
        assert google.operations() == [
            {
                "adGroupAdOperation": {
                    "create": {
                        "adGroup": f"{ACCOUNT}/adGroups/222",
                        "status": "PAUSED",
                        "ad": {
                            "finalUrls": ["https://example.com/shoes"],
                            "responsiveSearchAd": {
                                "headlines": [
                                    {"text": "Cruise to Mars", "pinnedField": "HEADLINE_1"},
                                    {"text": "Best space cruise line"},
                                    {"text": "Experience the stars"},
                                ],
                                "descriptions": [{"text": text} for text in DESCRIPTIONS],
                                "path1": "mars",
                            },
                        },
                    }
                }
            }
        ]
        assert answer == {"customer_id": CUSTOMER, "ad_id": "222~333", "ad_group_id": "222", "status": "PAUSED"}

    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            ({"headlines": HEADLINES[:2]}, "3 to 15 headlines, not 2"),
            ({"headlines": [f"Headline {number}" for number in range(16)]}, "3 to 15 headlines, not 16"),
            ({"headlines": [*HEADLINES, "cruise to mars "]}, "empty or repeated"),
            ({"headlines": [*HEADLINES, "x" * 31]}, "31 characters, and headlines have 30"),
            ({"descriptions": DESCRIPTIONS[:1]}, "2 to 4 descriptions, not 1"),
            ({"descriptions": [*DESCRIPTIONS, "x" * 91]}, "91 characters, and descriptions have 90"),
            ({"path1": "x" * 16}, "15 characters"),
            ({"path2": "x"}, "path2 needs path1"),
            ({"pins": {"Something else": "HEADLINE_1"}}, "not one of the texts"),
            ({"pins": {"Cruise to Mars": "DESCRIPTION_1"}}, "cannot go in DESCRIPTION_1"),
            ({"final_url": "example.com"}, "not the address of a page"),
            ({"final_url": "javascript:alert(1)"}, "not the address of a page"),
        ],
    )
    async def test_an_ad_google_would_refuse(self, google: Google, arguments: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            await call(ads.GoogleAdsCreateAd(), **{**ARGUMENTS["GoogleAdsCreateAd"], **arguments})
        assert google.requests == []

    async def test_a_text_that_is_filled_in_when_shown_may_be_longer(self, google: Google) -> None:
        google.answers(made(("adGroupAdResult", "adGroupAds/222~333")))
        long = "{KeyWord:Cheap Running Shoes} Sale"
        assert len(long) > 30
        await call(ads.GoogleAdsCreateAd(), **{**ARGUMENTS["GoogleAdsCreateAd"], "headlines": [*HEADLINES, long]})

    async def test_the_texts_that_stay_keep_their_place(self, google: Google) -> None:
        google.answers(rows(NOW), made(("adResult", "ads/333")))
        answer = await call(
            ads.GoogleAdsUpdateAd(), ad_id="222~333", headlines=["Cruise to Mars", "New one", "Experience the stars"]
        )
        assert "WHERE ad_group.id = 222 AND ad_group_ad.ad.id = 333 LIMIT 1" in google.query(0)
        headlines = [
            {"text": "Cruise to Mars", "pinnedField": "HEADLINE_1"},
            {"text": "New one"},
            {"text": "Experience the stars"},
        ]
        assert google.operations() == [
            {
                "adOperation": {
                    "update": {"resourceName": f"{ACCOUNT}/ads/333", "responsiveSearchAd": {"headlines": headlines}},
                    "updateMask": "responsiveSearchAd.headlines",
                }
            }
        ]
        assert answer["before"] == {
            "headlines": [
                {"text": "Cruise to Mars", "pinned": "HEADLINE_1"},
                {"text": "Best space cruise line"},
                {"text": "Experience the stars"},
            ]
        }

    async def test_new_places_for_the_texts_there_are(self, google: Google) -> None:
        google.answers(rows(NOW), made(("adResult", "ads/333")))
        await call(ads.GoogleAdsUpdateAd(), ad_id="222~333", pins={DESCRIPTIONS[0]: "DESCRIPTION_1"})
        change = google.operations()[0]["adOperation"]
        assert change["updateMask"] == "responsiveSearchAd.headlines,responsiveSearchAd.descriptions"
        texts = change["update"]["responsiveSearchAd"]
        assert texts["headlines"] == [{"text": text} for text in HEADLINES]
        assert texts["descriptions"][0] == {"text": DESCRIPTIONS[0], "pinnedField": "DESCRIPTION_1"}

    async def test_the_page_and_the_path(self, google: Google) -> None:
        google.answers(rows(NOW), made(("adResult", "ads/333")))
        answer = await call(ads.GoogleAdsUpdateAd(), ad_id="222~333", final_url="https://e.com/a", path2="sale")
        assert answer["changed"] == {"path2": "sale", "final_url": "https://e.com/a"}
        assert answer["before"] == {"path2": None, "final_url": "https://example.com/shoes"}
        assert google.operations()[0]["adOperation"] == {
            "update": {
                "resourceName": f"{ACCOUNT}/ads/333",
                "responsiveSearchAd": {"path2": "sale"},
                "finalUrls": ["https://e.com/a"],
            },
            "updateMask": "responsiveSearchAd.path2,finalUrls",
        }

    async def test_an_ad_that_cannot_be_changed(self, google: Google) -> None:
        google.answers(rows({"adGroupAd": {"ad": {"id": "333", "type": "IMAGE_AD"}}}), rows(), rows(NOW))
        with pytest.raises(ValueError, match="that is a IMAGE_AD"):
            await call(ads.GoogleAdsUpdateAd(), ad_id="222~333", path1="x")
        with pytest.raises(ValueError, match="no ad 222~333"):
            await call(ads.GoogleAdsUpdateAd(), ad_id="222~333", path1="x")
        with pytest.raises(ValueError, match="not one of the texts"):
            await call(ads.GoogleAdsUpdateAd(), ad_id="222~333", pins={"Other": "HEADLINE_1"})
        with pytest.raises(ValueError, match="nothing to change"):
            await call(ads.GoogleAdsUpdateAd(), ad_id="222~333")
        assert google.calls == [SEARCH] * 3


class TestKeywords:
    async def test_added_paused(self, google: Google) -> None:
        results = [
            ("adGroupCriterionResult", "adGroupCriteria/222~444"),
            ("adGroupCriterionResult", "adGroupCriteria/222~445"),
        ]
        google.answers(CAMPAIGN_ROW(), CAMPAIGN_ROW(), made(*results))
        answer = await call(
            ads.GoogleAdsAddKeywords(),
            ad_group_id="222",
            keywords=["red  shoes ", "red shoes", "boots"],
            match_type="PHRASE",
            cpc_bid=0.85,
        )
        assert google.sent()["partialFailure"] is True
        assert google.operations()[0] == {
            "adGroupCriterionOperation": {
                "create": {
                    "adGroup": f"{ACCOUNT}/adGroups/222",
                    "status": "PAUSED",
                    "keyword": {"text": "red shoes", "matchType": "PHRASE"},
                    "cpcBidMicros": "850000",
                }
            }
        }
        assert answer == {
            "customer_id": CUSTOMER,
            "added": [{"text": "red shoes", "keyword_id": "222~444"}, {"text": "boots", "keyword_id": "222~445"}],
            "ad_group_id": "222",
            "match_type": "PHRASE",
            "status": "PAUSED",
            "cpc_bid": 0.85,
            "currency": "EUR",
        }

    async def test_the_ones_google_refuses(self, google: Google) -> None:
        error = problem(
            "KEYWORD_HAS_INVALID_CHARS",
            "Keyword text has invalid chars.",
            "criterionError",
            location=path(("mutate_operations", 1), "ad_group_criterion_operation", "create", "keyword", "text"),
        )
        reply = {
            "mutateOperationResponses": [
                {"adGroupCriterionResult": {"resourceName": f"{ACCOUNT}/adGroupCriteria/222~444"}},
                {},
                {"adGroupCriterionResult": {"resourceName": f"{ACCOUNT}/adGroupCriteria/222~446"}},
            ],
            "partialFailureError": failure(error),
        }
        google.answers(CAMPAIGN_ROW(), ok(reply))
        answer = await call(
            ads.GoogleAdsAddKeywords(), ad_group_id="222", keywords=["a", "b!", "c"], match_type="EXACT"
        )
        assert answer["added"] == [{"text": "a", "keyword_id": "222~444"}, {"text": "c", "keyword_id": "222~446"}]
        assert answer["failed"] == [
            {
                "text": "b!",
                "problem": "KEYWORD_HAS_INVALID_CHARS: Keyword text has invalid chars. Field: create.keyword.text.",
            }
        ]

    async def test_an_error_in_the_first_one(self, google: Google) -> None:
        # Google may leave the index out of the first element.
        error = problem("DUPLICATE", location=path("mutate_operations", "ad_group_criterion_operation"))
        google.answers(
            CAMPAIGN_ROW(), ok({"mutateOperationResponses": [{}, {}], "partialFailureError": failure(error)})
        )
        answer = await call(ads.GoogleAdsAddKeywords(), ad_group_id="222", keywords=["a", "b"], match_type="EXACT")
        assert [one["text"] for one in answer["failed"]] == ["a"]

    async def test_all_refused(self, google: Google) -> None:
        errors = [problem("DUPLICATE", f"Number {n}.", location=path(("mutate_operations", n))) for n in range(2)]
        google.answers(CAMPAIGN_ROW(), ok({"partialFailureError": failure(*errors)}))
        with pytest.raises(GoogleAdsError, match="accepted none of the keywords. DUPLICATE: Number 0. | .*Number 1"):
            await call(ads.GoogleAdsAddKeywords(), ad_group_id="222", keywords=["a", "b"], match_type="EXACT")

    @pytest.mark.parametrize("error", [failure(problem("ODD")), {"code": 3, "message": "Odd."}])
    async def test_refused_without_saying_which(self, google: Google, error: dict[str, Any]) -> None:
        google.answers(CAMPAIGN_ROW(), ok({"mutateOperationResponses": [{}, {}], "partialFailureError": error}))
        with pytest.raises(GoogleAdsError, match="without saying which. .*may have been made"):
            await call(ads.GoogleAdsAddKeywords(), ad_group_id="222", keywords=["a", "b"], match_type="EXACT")

    async def test_only_validating(self, google: Google) -> None:
        error = problem("DUPLICATE", location=path(("mutate_operations", 1)))
        google.answers(CAMPAIGN_ROW(), ok({"partialFailureError": failure(error)}))
        answer = await call(
            ads.GoogleAdsAddKeywords(), ad_group_id="222", keywords=["a", "b"], match_type="EXACT", validate_only=True
        )
        assert google.sent()["validateOnly"] is True
        assert (answer["added"], answer["validate_only"]) == ([{"text": "a"}], True)
        assert answer["failed"][0]["text"] == "b"

    @pytest.mark.parametrize("wrong", ["[red shoes]", '"red shoes"', "-free", "+red +shoes", "", "x" * 81, "a " * 11])
    async def test_not_a_keyword(self, google: Google, wrong: str) -> None:
        for tool, where in (
            (ads.GoogleAdsAddKeywords(), {"ad_group_id": "222"}),
            (ads.GoogleAdsAddNegativeKeywords(), {"campaign_id": "111"}),
        ):
            with pytest.raises(ValueError, match="Nothing was sent"):
                await call(tool, keywords=["good", wrong], match_type="EXACT", **where)
        assert google.requests == []

    async def test_bids(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(), CAMPAIGN_ROW(), made(("adGroupCriterionResult", "adGroupCriteria/222~444")))
        answer = await call(ads.GoogleAdsUpdateKeywordBids(), keyword_ids=["222~444", "222~444"], cpc_bid=0.85)
        assert f"ad_group_criterion.resource_name IN ('{ACCOUNT}/adGroupCriteria/222~444') LIMIT 1" in google.query(0)
        assert google.operations() == [
            {
                "adGroupCriterionOperation": {
                    "update": {"resourceName": f"{ACCOUNT}/adGroupCriteria/222~444", "cpcBidMicros": "850000"},
                    "updateMask": "cpcBidMicros",
                }
            }
        ]
        assert answer == {
            "customer_id": CUSTOMER,
            "cpc_bid": 0.85,
            "currency": "EUR",
            "keywords": [{"keyword_id": "222~444", "text": "red shoes", "cpc_bid_before": 0.7}],
        }

    async def test_bids_of_what_has_none(self, google: Google) -> None:
        negative = {"resourceName": f"{ACCOUNT}/adGroupCriteria/222~9", "negative": True}
        google.answers(rows(), rows({"adGroupCriterion": negative}))
        with pytest.raises(ValueError, match="no keyword 222~9"):
            await call(ads.GoogleAdsUpdateKeywordBids(), keyword_ids=["222~9"], cpc_bid=1)
        with pytest.raises(ValueError, match="222~9 are negative"):
            await call(ads.GoogleAdsUpdateKeywordBids(), keyword_ids=["222~9"], cpc_bid=1)
        assert google.calls == [SEARCH] * 2

    @pytest.mark.parametrize(
        ("where", "operation", "owner", "result"),
        [
            (
                {"campaign_id": "111"},
                "campaignCriterionOperation",
                {"campaign": f"{ACCOUNT}/campaigns/111", "negative": True},
                ("campaignCriterionResult", "campaignCriteria/111~9"),
            ),
            (
                {"ad_group_id": "222"},
                "adGroupCriterionOperation",
                {"adGroup": f"{ACCOUNT}/adGroups/222", "negative": True},
                ("adGroupCriterionResult", "adGroupCriteria/222~9"),
            ),
            (
                {"list_id": "66"},
                "sharedCriterionOperation",
                {"sharedSet": f"{ACCOUNT}/sharedSets/66"},
                ("sharedCriterionResult", "sharedCriteria/66~9"),
            ),
        ],
    )
    async def test_negative(
        self, google: Google, where: dict[str, str], operation: str, owner: dict[str, Any], result: tuple[str, str]
    ) -> None:
        google.answers(made(result))
        answer = await call(ads.GoogleAdsAddNegativeKeywords(), keywords=["free"], match_type="BROAD", **where)
        keyword = {"text": "free", "matchType": "BROAD"}
        assert google.operations() == [{operation: {"create": {**owner, "keyword": keyword}}}]
        assert answer["added"] == [{"text": "free", "negative_keyword_id": result[1].split("/")[1]}]

    @pytest.mark.parametrize("where", [{}, {"campaign_id": "111", "list_id": "66"}])
    async def test_one_place_for_negatives(self, where: dict[str, str]) -> None:
        with pytest.raises(ValueError, match="Pass one of"):
            await call(ads.GoogleAdsAddNegativeKeywords(), keywords=["free"], match_type="BROAD", **where)


# ---------------------------------------------------------------------------
# Turning on and off, and removing
# ---------------------------------------------------------------------------


class TestSpending:
    async def test_nothing_is_created_running(self, google: Google) -> None:
        """Whatever is created and can spend goes paused, and no argument changes that."""
        created = {
            "GoogleAdsCreateCampaign": "campaignOperation",
            "GoogleAdsCreateAdGroup": "adGroupOperation",
            "GoogleAdsCreateAd": "adGroupAdOperation",
            "GoogleAdsAddKeywords": "adGroupCriterionOperation",
        }
        for name, operation in created.items():
            tool = getattr(ads, name)()
            assert "status" not in tool.params_model.model_fields
            google.replies = [CAMPAIGN_ROW(), made(("x", "y/1"))]
            if name == "GoogleAdsCreateAd":
                google.replies.pop(0)
            await call(tool, **ARGUMENTS[name])
            sent = [change[operation]["create"] for change in google.operations() if operation in change]
            assert [one["status"] for one in sent] == ["PAUSED"], name

    async def test_only_one_tool_turns_anything_on(self) -> None:
        source = Path(ads.__file__).read_text(encoding="utf-8")
        assert source.count('_switch(login, chosen, "ENABLED"') == 1
        assert '"status": "ENABLED"' not in source

    async def test_enable(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(), ok())
        answer = await call(
            ads.GoogleAdsEnable(),
            campaign_ids=["111", "111"],
            ad_group_ids=["222"],
            ad_ids=["222~333"],
            keyword_ids=["222~444"],
            asset_group_ids=["99"],
        )
        names = {
            "campaignOperation": "campaigns/111",
            "adGroupOperation": "adGroups/222",
            "adGroupAdOperation": "adGroupAds/222~333",
            "adGroupCriterionOperation": "adGroupCriteria/222~444",
            "assetGroupOperation": "assetGroups/99",
        }
        assert google.operations() == [
            {operation: {"update": {"resourceName": f"{ACCOUNT}/{name}", "status": "ENABLED"}, "updateMask": "status"}}
            for operation, name in names.items()
        ]
        assert "partialFailure" not in google.sent()
        assert answer["currency"] == "EUR"
        assert answer["campaigns"] == [
            {"campaign_id": "111", "name": "Shoes", "status_before": "PAUSED", "daily_budget": 25.0}
        ]

    async def test_enable_a_campaign_with_a_budget_for_all_its_days(self, google: Google) -> None:
        google.answers(CAMPAIGN_ROW(amountMicros=None, totalAmountMicros="900000000"), ok())
        campaign = (await call(ads.GoogleAdsEnable(), campaign_ids=["111"]))["campaigns"][0]
        assert campaign["total_budget"] == 900.0
        assert "daily_budget" not in campaign

    async def test_a_campaign_that_cannot_be_enabled(self, google: Google) -> None:
        google.answers(rows({"campaign": {"id": "111", "status": "REMOVED"}}), rows())
        with pytest.raises(ValueError, match="111 was removed"):
            await call(ads.GoogleAdsEnable(), campaign_ids=["111"])
        with pytest.raises(ValueError, match="no campaign 111"):
            await call(ads.GoogleAdsEnable(), campaign_ids=["111"])
        assert google.calls == [SEARCH] * 2

    async def test_pause(self, google: Google) -> None:
        google.answers(ok())
        answer = await call(ads.GoogleAdsPause(), campaign_ids=["111"], keyword_ids=["222~444"])
        assert google.operations() == [
            {
                "campaignOperation": {
                    "update": {"resourceName": f"{ACCOUNT}/campaigns/111", "status": "PAUSED"},
                    "updateMask": "status",
                }
            },
            {
                "adGroupCriterionOperation": {
                    "update": {"resourceName": f"{ACCOUNT}/adGroupCriteria/222~444", "status": "PAUSED"},
                    "updateMask": "status",
                }
            },
        ]
        assert answer == {
            "customer_id": CUSTOMER,
            "paused": {"campaign_ids": ["111"], "keyword_ids": ["222~444"]},
        }

    async def test_remove(self, google: Google) -> None:
        negative = {"campaignCriterion": {"resourceName": f"{ACCOUNT}/campaignCriteria/111~9"}}
        google.answers(ok({"results": [negative]}), ok())
        await call(
            ads.GoogleAdsRemove(),
            ad_ids=["222~333"],
            campaign_negative_keyword_ids=["111~9"],
            ad_group_negative_keyword_ids=["222~9"],
            list_negative_keyword_ids=["66~9"],
        )
        assert google.operations() == [
            {"adGroupAdOperation": {"remove": f"{ACCOUNT}/adGroupAds/222~333"}},
            {"campaignCriterionOperation": {"remove": f"{ACCOUNT}/campaignCriteria/111~9"}},
            {"adGroupCriterionOperation": {"remove": f"{ACCOUNT}/adGroupCriteria/222~9"}},
            {"sharedCriterionOperation": {"remove": f"{ACCOUNT}/sharedCriteria/66~9"}},
        ]

    async def test_a_location_is_not_removed_as_a_negative_keyword(self, google: Google) -> None:
        google.answers(ok())
        with pytest.raises(ValueError, match="111~2724 is not a negative keyword"):
            await call(ads.GoogleAdsRemove(), campaign_negative_keyword_ids=["111~2724"])
        assert "campaign_criterion.type = 'KEYWORD' AND campaign_criterion.negative = TRUE" in google.query()
        assert google.calls == [SEARCH]

    @pytest.mark.parametrize("name", ["GoogleAdsEnable", "GoogleAdsPause", "GoogleAdsRemove"])
    async def test_nothing_chosen(self, name: str) -> None:
        with pytest.raises(ValueError, match="at least one of campaign_ids"):
            await call(getattr(ads, name)(), ad_ids=[])

    @pytest.mark.parametrize("name", ["GoogleAdsEnable", "GoogleAdsPause", "GoogleAdsRemove"])
    async def test_only_validating(self, google: Google, name: str) -> None:
        google.answers(ok())
        answer = await call(getattr(ads, name)(), ad_group_ids=["222"], validate_only=True)
        assert google.sent()["validateOnly"] is True
        assert answer["validate_only"] is True


class TestRecommendations:
    NAME = f"{ACCOUNT}/recommendations/MTIz"

    def budget(self, kind: str = "campaignBudgetRecommendation", **amounts: str) -> dict[str, Any]:
        amounts = {"currentBudgetAmountMicros": "25000000", "recommendedBudgetAmountMicros": "40000000", **amounts}
        return {
            "recommendation": {
                "resourceName": self.NAME,
                "type": "CAMPAIGN_BUDGET",
                "campaign": f"{ACCOUNT}/campaigns/111",
                kind: amounts,
                "impact": {
                    "baseMetrics": {"clicks": 10.0, "costMicros": "175000000"},
                    "potentialMetrics": {"clicks": 16.0, "costMicros": "280000000"},
                },
            }
        }

    async def test_list(self, google: Google) -> None:
        google.answers(rows(self.budget()))
        answer = await call(ads.GoogleAdsListRecommendations(), types=["campaign_budget"], campaign_id="111")
        assert google.query().partition(" FROM ")[2] == (
            "recommendation WHERE recommendation.dismissed = FALSE AND recommendation.type IN ('CAMPAIGN_BUDGET') AND "
            f"recommendation.campaign = '{ACCOUNT}/campaigns/111' ORDER BY recommendation.type LIMIT 51"
        )
        assert answer["recommendations"] == [
            {
                "recommendation_id": "MTIz",
                "type": "CAMPAIGN_BUDGET",
                "campaign_id": "111",
                "would_set": {"currentBudgetAmount": 25.0, "recommendedBudgetAmount": 40.0},
                "now": {"clicks": 10.0, "cost": 175.0},
                "expected": {"clicks": 16.0, "cost": 280.0},
            }
        ]

    async def test_a_raise_has_to_be_said(self, google: Google) -> None:
        google.answers(rows(self.budget()), rows(self.budget()), ok({"results": [{"resourceName": self.NAME}]}))
        tool = ads.GoogleAdsApplyRecommendation()
        with pytest.raises(ValueError, match=r"from 25.00 EUR to 40.00 EUR.*allow_increase"):
            await call(tool, recommendation_id="MTIz")
        assert google.calls == [SEARCH]
        answer = await call(tool, recommendation_id=self.NAME, allow_increase=True)
        assert google.calls[-1] == f"POST /{ads._API_VERSION}/{ACCOUNT}/recommendations:apply"
        assert google.sent() == {"operations": [{"resourceName": self.NAME}]}
        assert answer["applied"]["would_set"]["recommendedBudgetAmount"] == 40.0
        assert answer["currency"] == "EUR"

    async def test_a_budget_inside_another_recommendation(self, google: Google) -> None:
        inner = {"budgetRecommendation": {"recommendedBudgetAmountMicros": "40000000"}}
        row = {"recommendation": {"type": "MOVE_UNUSED_BUDGET", "moveUnusedBudgetRecommendation": inner}}
        google.answers(rows(row), rows({"recommendation": {"type": "MARGINAL_ROI_CAMPAIGN_BUDGET"}}))
        with pytest.raises(ValueError, match="to 40.00 EUR"):
            await call(ads.GoogleAdsApplyRecommendation(), recommendation_id="MTIz")
        with pytest.raises(ValueError, match="does not say the amount"):
            await call(ads.GoogleAdsApplyRecommendation(), recommendation_id="MTIz")
        assert google.calls == [SEARCH] * 2

    async def test_the_limit_of_the_tool(self, google: Google) -> None:
        google.answers(rows(self.budget()))
        with pytest.raises(ValueError, match="over the most this tool may set, 30.00"):
            tool = ads.GoogleAdsApplyRecommendation(max_daily_budget=30)
            await call(tool, recommendation_id="MTIz", allow_increase=True)
        assert google.calls == [SEARCH]

    async def test_one_that_does_not_touch_the_budget(self, google: Google) -> None:
        google.answers(rows({"recommendation": {"resourceName": self.NAME, "type": "SITELINK_ASSET"}}), ok())
        await call(ads.GoogleAdsApplyRecommendation(), recommendation_id="MTIz")
        assert len(google.requests) == 2

    async def test_one_that_is_gone(self, google: Google) -> None:
        google.answers(rows())
        with pytest.raises(ValueError, match="no longer there"):
            await call(ads.GoogleAdsApplyRecommendation(), recommendation_id="MTIz")

    async def test_applying_is_not_tried_again(self, google: Google) -> None:
        google.answers(rows({"recommendation": {"type": "KEYWORD"}}), httpx.ReadTimeout("late"))
        with pytest.raises(GoogleAdsError, match="change to the account may have been made"):
            await call(ads.GoogleAdsApplyRecommendation(), recommendation_id="MTIz")
        assert len(google.requests) == 2

    async def test_dismiss(self, google: Google) -> None:
        google.answers(ok())
        answer = await call(ads.GoogleAdsDismissRecommendations(), recommendation_ids=["MTIz", self.NAME, "NDU2"])
        assert google.calls == [f"POST /{ads._API_VERSION}/{ACCOUNT}/recommendations:dismiss"]
        assert [one["resourceName"].split("/")[-1] for one in google.sent()["operations"]] == ["MTIz", "NDU2"]
        assert answer["dismissed"] == ["MTIz", "NDU2"]

    @pytest.mark.parametrize("wrong", ["a b", "customers/1112223333/recommendations/MTIz", "' OR", "../campaigns"])
    async def test_not_a_recommendation(self, wrong: str) -> None:
        with pytest.raises(ValueError, match="not a recommendation of this account"):
            await call(ads.GoogleAdsApplyRecommendation(), recommendation_id=wrong)
        with pytest.raises(ValueError, match="not a recommendation of this account"):
            await call(ads.GoogleAdsDismissRecommendations(), recommendation_ids=[wrong])


# ---------------------------------------------------------------------------
# Uploading conversions
# ---------------------------------------------------------------------------


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class TestPersonalData:
    """The examples are the ones of https://developers.google.com/data-manager/api/devguides/concepts/formatting."""

    @pytest.mark.parametrize(
        ("given", "normalized"),
        [
            ("john.smith@example.com", "john.smith@example.com"),
            (" John.Smith@Example.com ", "john.smith@example.com"),
            ("cloudy.sanfrancisco+shopping@gmail.com", "cloudysanfrancisco@gmail.com"),
            ("J.Doe@GoogleMail.com", "jdoe@googlemail.com"),
            ("user.name+NYC@Example.com", "user.name+nyc@example.com"),
            ("jo hn@example.com", "john@example.com"),
        ],
    )
    def test_email(self, given: str, normalized: str) -> None:
        assert ads._hashed_email(given) == sha(normalized)

    def test_the_hashes_google_gives(self) -> None:
        known = {
            ads._hashed_email("john.smith@example.com"): (
                "8E621E3D0368631D263D07A351FA8D34FBA0D17C15FBCDEC11A5F58008D022A0"
            ),
            ads._hashed_phone("+1 (800) 555-0199"): "78724165620B8A76386CAB242569EBC85DD2346F3F5AE88DC13BB57E31020B90",
            ads._hashed_name(" John "): "96D9632F363564CC3032521409CF22A852F2032EEC099ED5967C0D000CEC607A",
            ads._hashed_name("Smith-Jones"): "DB98D2607EFFFA28AFF66975868BF54C075ECA7157E35064DCE08E20B85B1081",
        }
        assert {ours: theirs.lower() for ours, theirs in known.items()} == {ours: ours for ours in known}

    def test_what_comes_hashed_is_not_hashed_again(self) -> None:
        assert ads._hashed_email(sha("a").upper()) == sha("a")
        assert ads._hashed_phone(sha("a").upper()) == sha("a")
        assert ads._hashed_name(sha("a")) == sha("a")

    @pytest.mark.parametrize(
        "wrong", ["john", "@example.com", "john@", "a@b@example.com", "+tag@gmail.com", "a@localhost"]
    )
    def test_not_an_email(self, wrong: str) -> None:
        assert ads._hashed_email(wrong) is None

    @pytest.mark.parametrize("given", ["+44 (0)20 7946 0958", "+44 20 7946-0958", " +44.20.7946.0958 "])
    def test_phone(self, given: str) -> None:
        assert ads._hashed_phone(given) == sha("+442079460958")

    @pytest.mark.parametrize(
        "wrong", ["600000000", "0034600000000", "+12", "phone", "+" + "1" * 16, "+34600000000 ext 12", "+٣٤٦٠٠٠٠٠٠٠٠"]
    )
    def test_not_a_whole_phone(self, wrong: str) -> None:
        assert ads._hashed_phone(wrong) is None


class TestUploadConversions:
    PERSON = {
        "time": "2026-12-01T10:00:00+01:00",
        "gclid": "GCLID_1",
        "email": "John.Smith@example.com",
        "phone": "+1 800 555 0199",
        "first_name": "John",
        "last_name": "Smith-Jones",
        "postal_code": "94045",
        "country_code": "us",
        "value": 149.9,
        "currency_code": "eur",
        "transaction_id": "A-1",
    }

    async def upload(self, *conversions: dict[str, Any], **arguments: Any) -> Any:
        given = {
            "conversion_action_id": "555",
            "event_source": "IN_STORE",
            "conversions": list(conversions),
            **arguments,
        }
        return await call(ads.GoogleAdsUploadConversions(), **given)

    async def test_what_is_sent(self, google: Google) -> None:
        google.answers(ok({"requestId": "req-1"}))
        answer = await self.upload(
            self.PERSON,
            {"time": "2026-12-02T09:30:00Z", "wbraid": "W_1"},
            login_customer_id=MANAGER,
            ad_user_data_consent="CONSENT_GRANTED",
            ad_personalization_consent="CONSENT_DENIED",
        )
        assert str(google.requests[0].url) == "https://datamanager.googleapis.com/v1/events:ingest"
        assert "login-customer-id" not in google.requests[0].headers
        assert google.sent() == {
            "destinations": [
                {
                    "operatingAccount": {"accountType": "GOOGLE_ADS", "accountId": CUSTOMER},
                    "loginAccount": {"accountType": "GOOGLE_ADS", "accountId": MANAGER},
                    "productDestinationId": "555",
                }
            ],
            "encoding": "HEX",
            "consent": {"adUserData": "CONSENT_GRANTED", "adPersonalization": "CONSENT_DENIED"},
            "events": [
                {
                    "eventSource": "IN_STORE",
                    "eventTimestamp": "2026-12-01T10:00:00+01:00",
                    "adIdentifiers": {"gclid": "GCLID_1"},
                    "userData": {
                        "userIdentifiers": [
                            {"emailAddress": sha("john.smith@example.com")},
                            {"phoneNumber": sha("+18005550199")},
                            {
                                "address": {
                                    "givenName": sha("john"),
                                    "familyName": sha("smith-jones"),
                                    "postalCode": "94045",
                                    "regionCode": "US",
                                }
                            },
                        ]
                    },
                    "conversionValue": 149.9,  # in currency, not in micros
                    "currency": "EUR",
                    "transactionId": "A-1",
                },
                {
                    "eventSource": "IN_STORE",
                    "eventTimestamp": "2026-12-02T09:30:00+00:00",
                    "adIdentifiers": {"wbraid": "W_1"},
                },
            ],
        }
        assert answer["request_id"] == "req-1"
        assert answer["received"] == 2

    async def test_personal_data_never_leaves_nor_comes_back_as_it_is(self, google: Google) -> None:
        google.answers(ok({"requestId": "req-1"}))
        answer = await self.upload(self.PERSON)
        sent = google.requests[0].content.decode().lower()
        for secret in ("smith", "john", "800555", "555 0199"):
            assert secret not in sent
            assert secret not in json.dumps(answer).lower()

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"time": "2026-12-01T10:00:00"}, "time has to be"),
            ({"time": "yesterday"}, "time has to be"),
            ({"gbraid": "G"}, "only one of gclid, gbraid and wbraid"),
            ({"email": "john.smith"}, "email is not one"),
            ({"phone": "800 555 0199"}, "country code"),
            ({"phone": "+1 800 555 0199 x12"}, "only the number"),
            ({"postal_code": None}, "go together"),
            ({"country_code": "USA"}, "two letters"),
            ({"currency_code": None}, "value needs its currency_code"),
            ({"currency_code": "euros"}, "value needs its currency_code"),
        ],
    )
    async def test_one_that_is_wrong_stops_them_all(self, google: Google, change: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=rf"Nothing was sent. conversions\[1\]: .*{message}") as raised:
            await self.upload(CONVERSION, {**self.PERSON, **change})
        assert google.requests == []
        # The error goes to the model and to the trace: it says which one, not whose.
        assert "smith" not in str(raised.value).lower()
        assert "555" not in str(raised.value)

    async def test_nothing_to_match_it_with(self) -> None:
        with pytest.raises(ValueError, match="cannot match it to an ad"):
            await self.upload({"time": "2026-12-01T10:00:00Z"})

    async def test_many_wrong_ones(self) -> None:
        with pytest.raises(ValueError, match="and 5 more") as raised:
            await self.upload(*({"time": "x", "gclid": "g"} for _ in range(15)))
        assert len(str(raised.value)) < 2_000

    async def test_only_validating(self, google: Google) -> None:
        warning = {"field": "events[0].userData", "description": "Not used.", "reason": "X"}
        google.answers(ok({"requestId": "req-1", "fieldWarnings": [warning]}))
        answer = await self.upload(CONVERSION, validate_only=True)
        assert google.sent()["validateOnly"] is True
        assert "consent" not in google.sent()
        assert answer == {
            "validate_only": True,
            "note": "Google would accept this. Nothing was changed.",
            "customer_id": CUSTOMER,
            "conversion_action_id": "555",
            "received": 1,
            "warnings": ["events[0].userData: Not used."],
        }

    async def test_refused(self, google: Google) -> None:
        violation = {"field": "events[0].adIdentifiers.gclid", "description": "Invalid.", "reason": "INVALID_GCLID"}
        details = [{"@type": "type.googleapis.com/google.rpc.BadRequest", "fieldViolations": [violation]}]
        error = {"code": 400, "message": "There was a problem with the request.", "details": details}
        google.answers(httpx.Response(400, json={"error": error}))
        with pytest.raises(GoogleAdsError, match=r"INVALID_GCLID: events\[0\].adIdentifiers.gclid: Invalid"):
            await self.upload(CONVERSION)

    async def test_cut_half_way(self, google: Google) -> None:
        google.answers(httpx.ReadTimeout("late"))
        with pytest.raises(GoogleAdsError, match="may have been made"):
            await self.upload(CONVERSION)
        assert len(google.requests) == 1

    @pytest.mark.parametrize("number", [0, 2_001])
    def test_how_many(self, number: int) -> None:
        arguments = {**ARGUMENTS["GoogleAdsUploadConversions"], "conversions": [CONVERSION] * number}
        with pytest.raises(ValidationError):
            ads.GoogleAdsUploadConversions().params_model.model_validate(arguments)

    async def test_through_the_tool(self, google: Google) -> None:
        google.answers(ok({"requestId": "req-1"}))
        tool = ads.GoogleAdsUploadConversions(tracing_provider=None)
        result = await tool(**ARGUMENTS["GoogleAdsUploadConversions"]).collect()
        assert result.status.code == "success", result.error
        assert result.output["request_id"] == "req-1"

    async def test_status(self, google: Google) -> None:
        status = {
            "destination": {
                "operatingAccount": {"accountType": "GOOGLE_ADS", "accountId": CUSTOMER},
                "productDestinationId": "555",
            },
            "requestStatus": "PARTIAL_SUCCESS",
            "eventsIngestionStatus": {"recordCount": "10"},
            "errorInfo": {
                "errorCounts": [
                    {"reason": "PROCESSING_ERROR_REASON_INVALID_GCLID", "recordCount": "2", "recordIndices": [3, 7]}
                ]
            },
        }
        google.answers(ok({"requestStatusPerDestination": [status]}))
        answer = await call(ads.GoogleAdsGetUploadStatus(), request_id="req/1&x=2")
        assert google.requests[0].url.path == "/v1/requestStatus:retrieve"
        assert dict(google.requests[0].url.params) == {"requestId": "req/1&x=2"}
        assert answer == {
            "uploads": [
                {
                    "customer_id": CUSTOMER,
                    "conversion_action_id": "555",
                    "status": "PARTIAL_SUCCESS",
                    "received": 10,
                    "errors": [{"reason": "INVALID_GCLID", "conversions": 2, "numbers": [3, 7]}],
                }
            ]
        }
