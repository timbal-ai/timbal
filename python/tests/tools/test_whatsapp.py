"""WhatsApp tools against a simulated Graph API.

No network: requests stop at httpx's transport. The answers copy the examples of Meta's documentation, they were not
recorded from an account.
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import timbal.tools
from timbal.core.tool import Tool
from timbal.errors import CredentialNotAvailable
from timbal.platform.integrations import Integration
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.tools import whatsapp as wa
from timbal.tools.whatsapp import WhatsAppError
from timbal.types.file import File, _SignedContentUrl

TOKEN = "EAAMADEUPTOKEN0123456789"
NUMBER_ID = "106540352242922"
ACCOUNT_ID = "102290129340398"
API = "https://graph.facebook.com/v27.0"
MESSAGES = f"{API}/{NUMBER_ID}/messages"
TO = "+16505551234"
WAMID = "wamid.HBgLMTY0NjcwNDM1OTUVAgARGBI1RjQyNUE3NEYxMzAzMzQ5MkEA"
MEDIA_URL = "https://lookaside.fbsbx.com/whatsapp_business/attachments/?mid=133&ext=1&hash=abc"

PNG = b"\x89PNG\r\n\x1a\n made up"
OPUS = b"OggS\x00\x02 made up OpusHead made up"

TOOLS = [
    cls
    for name, cls in sorted(vars(wa).items())
    if isinstance(cls, type) and issubclass(cls, Tool) and name.startswith("WhatsApp")
]
READERS = {
    "WhatsAppGetMedia",
    "WhatsAppListTemplates",
    "WhatsAppGetTemplate",
    "WhatsAppListPhoneNumbers",
    "WhatsAppGetPhoneNumber",
    "WhatsAppGetBusinessProfile",
}

Reply = httpx.Response | Exception


def data_url(content: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(content).decode()}"


def ok(answer: Any, **headers: str) -> httpx.Response:
    return httpx.Response(200, json=answer, headers=headers)


def sent(**message: Any) -> httpx.Response:
    return ok(
        {
            "messaging_product": "whatsapp",
            "contacts": [{"input": TO, "wa_id": "16505551234"}],
            "messages": [{"id": WAMID, **message}],
        }
    )


def refused(code: int, message: str = "Refused", status: int = 400, details: str = "", **more: Any) -> httpx.Response:
    error = {"message": f"(#{code}) {message}", "type": "OAuthException", "code": code, "fbtrace_id": "AbCdEf123"}
    if details:
        error["error_data"] = {"messaging_product": "whatsapp", "details": details}
    return httpx.Response(status, json={"error": {**error, **more}})


class Graph:
    """Answers the requests in order, and keeps them."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: list[Reply] = []

    def answers(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    @property
    def calls(self) -> list[str]:
        return [f"{request.method} {str(request.url).split('?')[0]}" for request in self.requests]

    def params(self, index: int = -1) -> dict[str, str]:
        return dict(self.requests[index].url.params)

    def body(self, index: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


@pytest.fixture
def graph(monkeypatch: pytest.MonkeyPatch) -> Graph:
    simulated = Graph()

    async def handle(_self: Any, request: httpx.Request) -> httpx.Response:
        await request.aread()
        simulated.requests.append(request)
        assert simulated.replies, f"unexpected request: {request.method} {request.url}"
        reply = simulated.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return simulated


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHATSAPP_ACCESS_TOKEN", TOKEN)
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", NUMBER_ID)
    monkeypatch.setenv("WHATSAPP_BUSINESS_ACCOUNT_ID", ACCOUNT_ID)
    monkeypatch.setattr(wa, "_READ_RETRIES", (0, 0))


async def call(tool: Tool, **arguments: Any) -> Any:
    """Validate the arguments as a model's would be, and run the handler."""
    params = tool.params_model.model_validate(arguments)
    return await tool.handler(**{name: getattr(params, name) for name in type(params).model_fields})


def integration(monkeypatch: pytest.MonkeyPatch, **holds: str) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("whatsapp", "1")


async def message(graph: Graph, tool: Tool, **arguments: Any) -> dict[str, Any]:
    """What a send tool puts in its message, without what every message has."""
    graph.answers(sent())
    await call(tool, to=TO, **arguments)
    assert graph.calls[-1] == f"POST {MESSAGES}"
    body = graph.body()
    common = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": TO,
        "messaging_account_id": ACCOUNT_ID,
    }
    assert {name: body.pop(name) for name in common} == common
    return body


# ---------------------------------------------------------------------------
# The set of tools
# ---------------------------------------------------------------------------


class TestTools:
    def test_exported(self) -> None:
        assert len(TOOLS) == 27
        for cls in TOOLS:
            assert cls.__name__ in timbal.tools.__all__
            assert getattr(timbal.tools, cls.__name__) is cls

    def test_only_the_readers_are_read_only(self) -> None:
        assert {cls.__name__ for cls in TOOLS if cls().read_only} == READERS

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_the_connection_is_not_an_argument(self, cls: type[Tool]) -> None:
        own = {"access_token", "phone_number_id", "business_account_id", "integration"}
        assert not own & set(cls().params_model.model_fields)

    @pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)
    def test_config_masks_the_token(self, cls: Callable[..., Tool]) -> None:
        tool = cls(access_token=TOKEN, phone_number_id=NUMBER_ID)
        assert TOKEN not in json.dumps(tool.get_config(), default=str)
        assert TOKEN not in repr(tool)

    def test_free_form_messages_say_when_they_can_be_sent(self) -> None:
        for cls in TOOLS:
            tool = cls()
            if "to" in tool.params_model.model_fields and tool.name != "whatsapp_send_reaction":
                assert "24 hours" in str(tool.description), tool.name


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


class TestConnection:
    async def test_the_token_goes_in_the_authorization_header_only(self, graph: Graph) -> None:
        graph.answers(sent())
        await call(wa.WhatsAppSendText(), to=TO, text="Hi")
        [request] = graph.requests
        assert str(request.url) == MESSAGES
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        assert TOKEN.encode() not in request.content

    async def test_fields_win_over_the_integration(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        graph.answers(sent())
        connection = integration(monkeypatch, access_token="OTHER", phone_number_id="2", business_account_id="3")
        await call(
            wa.WhatsAppSendText(integration=connection, access_token=TOKEN, phone_number_id="7"), to=TO, text="Hi"
        )
        assert graph.calls == [f"POST {API}/7/messages"]
        assert graph.requests[0].headers["authorization"] == f"Bearer {TOKEN}"
        assert graph.body()["messaging_account_id"] == "3"

    async def test_integration(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        graph.answers(sent())
        connection = integration(monkeypatch, access_token="OTHER", phone_number_id="2")
        await call(wa.WhatsAppSendText(integration=connection), to=TO, text="Hi")
        assert graph.calls == [f"POST {API}/2/messages"]
        assert graph.requests[0].headers["authorization"] == "Bearer OTHER"
        assert "messaging_account_id" not in graph.body()

    async def test_the_environment_does_not_complete_an_integration(
        self, graph: Graph, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connection = integration(monkeypatch, access_token="OTHER")
        with pytest.raises(ValueError, match="phone_number_id") as caught:
            await call(wa.WhatsAppSendText(integration=connection), to=TO, text="Hi")
        assert not isinstance(caught.value, CredentialNotAvailable)
        assert not graph.requests

    async def test_only_an_absent_connection_can_be_replaced_by_the_platform(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("WHATSAPP_ACCESS_TOKEN")
        with pytest.raises(ValueError, match="WHATSAPP_ACCESS_TOKEN") as caught:
            await call(wa.WhatsAppSendText(), to=TO, text="Hi")
        assert not isinstance(caught.value, CredentialNotAvailable)
        monkeypatch.delenv("WHATSAPP_PHONE_NUMBER_ID")
        monkeypatch.delenv("WHATSAPP_BUSINESS_ACCOUNT_ID")
        with pytest.raises(CredentialNotAvailable):
            await call(wa.WhatsAppSendText(), to=TO, text="Hi")

    async def test_each_tool_asks_only_for_the_ids_it_uses(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("WHATSAPP_BUSINESS_ACCOUNT_ID")
        graph.answers(sent())
        await call(wa.WhatsAppSendText(), to=TO, text="Hi")
        with pytest.raises(ValueError, match="WHATSAPP_BUSINESS_ACCOUNT_ID"):
            await call(wa.WhatsAppListTemplates())
        monkeypatch.setenv("WHATSAPP_BUSINESS_ACCOUNT_ID", ACCOUNT_ID)
        monkeypatch.delenv("WHATSAPP_PHONE_NUMBER_ID")
        graph.answers(ok({"data": []}))
        await call(wa.WhatsAppListTemplates())

    @pytest.mark.parametrize("value", ["../me", "+1 650 555 1234", "1/messages"])
    async def test_an_id_that_is_not_one_is_refused(self, graph: Graph, value: str) -> None:
        with pytest.raises(ValueError, match="phone_number_id"):
            await call(wa.WhatsAppSendText(phone_number_id=value), to=TO, text="Hi")
        assert not graph.requests

    async def test_a_broken_token_is_refused_without_repeating_it(self, graph: Graph) -> None:
        with pytest.raises(ValueError) as caught:
            await call(wa.WhatsAppSendText(access_token=f"{TOKEN}\nX"), to=TO, text="Hi")
        assert TOKEN not in str(caught.value)
        assert not graph.requests


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


class TestRecipient:
    @pytest.mark.parametrize(
        ("to", "number"),
        [
            ("+16505551234", "+16505551234"),
            (" +1 (650) 555-1234 ", "+16505551234"),
            ("0034 600 111 222", "+34600111222"),
            ("+34\u00a0600.111.222", "+34600111222"),
            ("\u202a+34 600 11 12 22\u202c", "+34600111222"),
        ],
    )
    async def test_international_numbers(self, graph: Graph, to: str, number: str) -> None:
        graph.answers(sent())
        await call(wa.WhatsAppSendText(), to=to, text="Hi")
        assert graph.body()["to"] == number

    @pytest.mark.parametrize(
        "to",
        ["600111222", "16505551234", "+44 (0)20 7946 0000", "+0600111222", "+1650", "+1650555123412345", "Ana", ""],
    )
    async def test_what_could_reach_a_stranger_is_refused(self, graph: Graph, to: str) -> None:
        with pytest.raises(ValueError, match="country code"):
            await call(wa.WhatsAppSendText(), to=to, text="Hi")
        assert not graph.requests

    @pytest.mark.parametrize("to", ["US.13491208655302741918", "US.ENT.11815799212886844830"])
    async def test_user_ids_go_apart(self, graph: Graph, to: str) -> None:
        graph.answers(
            ok(
                {
                    "messaging_product": "whatsapp",
                    "contacts": [{"input": to, "user_id": to}],
                    "messages": [{"id": WAMID}],
                }
            )
        )
        result = await call(wa.WhatsAppSendText(), to=to, text="Hi")
        assert graph.body()["recipient"] == to
        assert "to" not in graph.body()
        assert result["recipient"] == {"input": to, "user_id": to}


class TestResult:
    async def test_accepted_is_not_delivered(self, graph: Graph) -> None:
        graph.answers(sent())
        result = await call(wa.WhatsAppSendText(), to=TO, text="Hi")
        assert result["message_id"] == WAMID
        assert result["status"] == "accepted"
        assert result["recipient"] == {"input": TO, "wa_id": "16505551234"}
        assert "not delivered yet" in result["note"]

    @pytest.mark.parametrize("status", ["held_for_quality_assessment", "paused"])
    async def test_a_template_on_hold_is_not_sent(self, graph: Graph, status: str) -> None:
        graph.answers(sent(message_status=status))
        result = await call(wa.WhatsAppSendTemplate(), to=TO, template="hello_world", language="en_US")
        assert result["status"] == status
        assert result["note"].startswith("Not sent")

    @pytest.mark.parametrize("answer", [{}, {"messages": []}, {"messages": [{}]}])
    async def test_an_answer_without_message_id(self, graph: Graph, answer: dict[str, Any]) -> None:
        graph.answers(ok(answer))
        with pytest.raises(WhatsAppError, match="may have been sent"):
            await call(wa.WhatsAppSendText(), to=TO, text="Hi")


class TestMessages:
    async def test_text(self, graph: Graph) -> None:
        body = await message(graph, wa.WhatsAppSendText(), text="See https://example.com", preview_url=True)
        assert body == {"type": "text", "text": {"preview_url": True, "body": "See https://example.com"}}

    @pytest.mark.parametrize("text", ["", "a" * 4097])
    async def test_text_length(self, graph: Graph, text: str) -> None:
        with pytest.raises(ValueError):
            await call(wa.WhatsAppSendText(), to=TO, text=text)
        assert not graph.requests

    async def test_reply(self, graph: Graph) -> None:
        body = await message(graph, wa.WhatsAppSendText(), text="Yes", reply_to_message_id="wamid.X")
        assert body["context"] == {"message_id": "wamid.X"}

    async def test_reaction(self, graph: Graph) -> None:
        body = await message(graph, wa.WhatsAppSendReaction(), message_id="wamid.X", emoji="😀")
        assert body == {"type": "reaction", "reaction": {"message_id": "wamid.X", "emoji": "😀"}}
        with pytest.raises(ValueError, match="emoji"):
            await call(wa.WhatsAppSendReaction(), to=TO, message_id="wamid.X", emoji=":smile:")

    async def test_location(self, graph: Graph) -> None:
        place = {"latitude": 37.44216251868683, "longitude": -0.00001, "name": "Philz Coffee"}
        body = await message(graph, wa.WhatsAppSendLocation(), location=place)
        assert body == {
            "type": "location",
            "location": {"latitude": "37.44216251868683", "longitude": "-0.00001", "name": "Philz Coffee"},
        }
        with pytest.raises(ValueError):
            await call(wa.WhatsAppSendLocation(), to=TO, location={"latitude": 137, "longitude": 0})

    async def test_contacts(self, graph: Graph) -> None:
        card = {
            "name": "Barbara J. Johnson",
            "first_name": "Barbara",
            "last_name": "Johnson",
            "phones": [
                {"number": "+1 650 555 9999", "type": "Home"},
                {"number": "+19175559999", "on_whatsapp": True},
            ],
            "emails": ["bjohnson@example.com"],
            "company": "Lucky Shrub",
            "job_title": "Lead Counsel",
            "websites": ["https://www.example.com"],
        }
        body = await message(graph, wa.WhatsAppSendContacts(), contacts=[card, {"name": "Ana"}])
        assert body == {
            "type": "contacts",
            "contacts": [
                {
                    "name": {
                        "formatted_name": "Barbara J. Johnson",
                        "first_name": "Barbara",
                        "last_name": "Johnson",
                    },
                    "phones": [
                        {"phone": "+16505559999", "type": "Home"},
                        {"phone": "+19175559999", "wa_id": "19175559999"},
                    ],
                    "emails": [{"email": "bjohnson@example.com"}],
                    "urls": [{"url": "https://www.example.com"}],
                    "org": {"company": "Lucky Shrub", "title": "Lead Counsel"},
                },
                {"name": {"formatted_name": "Ana", "first_name": "Ana"}},
            ],
        }


class TestInteractive:
    async def test_buttons(self, graph: Graph) -> None:
        body = await message(
            graph,
            wa.WhatsAppSendButtons(),
            body="Change your appointment?",
            buttons=[{"title": "Change", "id": "change-button"}, {"title": "Cancel"}],
            header_text="Appointment",
            footer="Lucky Shrub",
        )
        assert body == {
            "type": "interactive",
            "interactive": {
                "type": "button",
                "header": {"type": "text", "text": "Appointment"},
                "body": {"text": "Change your appointment?"},
                "footer": {"text": "Lucky Shrub"},
                "action": {
                    "buttons": [
                        {"type": "reply", "reply": {"id": "change-button", "title": "Change"}},
                        {"type": "reply", "reply": {"id": "Cancel", "title": "Cancel"}},
                    ]
                },
            },
        }

    async def test_buttons_with_a_picture(self, graph: Graph) -> None:
        body = await message(
            graph,
            wa.WhatsAppSendButtons(),
            body="Like it?",
            buttons=[{"title": "Yes"}],
            header_media_id="2762702990552401",
            header_media_type="image",
        )
        assert body["interactive"]["header"] == {"type": "image", "image": {"id": "2762702990552401"}}

    @pytest.mark.parametrize(
        ("arguments", "problem"),
        [
            ({"buttons": [{"title": "Yes"}, {"title": "Yes", "id": "2"}]}, "buttons are 'Yes'"),
            ({"buttons": [{"title": "Yes", "id": "1"}, {"title": "No", "id": "1"}]}, "button ids are '1'"),
            ({"buttons": [{"title": "a"}, {"title": "b"}, {"title": "c"}, {"title": "d"}]}, "at most 3"),
            ({"buttons": []}, "at least 1"),
            ({"buttons": [{"title": "a" * 21}]}, "at most 20"),
            ({"header_text": "Hi", "header_media_id": "1", "header_media_type": "image"}, "not both"),
            ({"header_media_id": "1"}, "image, video or document"),
            ({"header_file": data_url(OPUS, "audio/ogg")}, "not an audio"),
        ],
    )
    async def test_buttons_whatsapp_would_refuse(self, graph: Graph, arguments: dict[str, Any], problem: str) -> None:
        with pytest.raises(ValueError, match=problem):
            await call(wa.WhatsAppSendButtons(), **{"to": TO, "body": "?", "buttons": [{"title": "Yes"}], **arguments})
        assert not graph.requests

    async def test_list(self, graph: Graph) -> None:
        body = await message(
            graph,
            wa.WhatsAppSendList(),
            body="Which shipping option do you prefer?",
            button="Shipping Options",
            header_text="Choose",
            footer="Lucky Shrub",
            sections=[
                {
                    "title": "I want it ASAP!",
                    "rows": [{"id": "priority_express", "title": "Priority", "description": "Next day"}],
                },
                {"title": "I can wait", "rows": [{"title": "Ground"}]},
            ],
        )
        assert body == {
            "type": "interactive",
            "interactive": {
                "type": "list",
                "header": {"type": "text", "text": "Choose"},
                "body": {"text": "Which shipping option do you prefer?"},
                "footer": {"text": "Lucky Shrub"},
                "action": {
                    "button": "Shipping Options",
                    "sections": [
                        {
                            "title": "I want it ASAP!",
                            "rows": [{"id": "priority_express", "title": "Priority", "description": "Next day"}],
                        },
                        {"title": "I can wait", "rows": [{"id": "Ground", "title": "Ground"}]},
                    ],
                },
            },
        }

    @pytest.mark.parametrize(
        ("sections", "problem"),
        [
            ([{"title": "A", "rows": [{"title": f"a{i}"} for i in range(6)]}] * 2, "12 options"),
            ([{"title": "A", "rows": [{"title": "a"}]}, {"rows": [{"title": "b"}]}], "needs a title"),
            ([{"rows": [{"title": "a"}, {"title": "a"}]}], "option ids are 'a'"),
            ([{"rows": []}], "at least 1"),
        ],
    )
    async def test_lists_whatsapp_would_refuse(self, graph: Graph, sections: list[Any], problem: str) -> None:
        with pytest.raises(ValueError, match=problem):
            await call(wa.WhatsAppSendList(), to=TO, body="?", button="Options", sections=sections)
        assert not graph.requests

    async def test_link_button(self, graph: Graph) -> None:
        body = await message(
            graph,
            wa.WhatsAppSendLinkButton(),
            body="Tap the button below",
            button="See Dates",
            url="https://www.example.com?click_id=1",
            header_file="https://www.example.com/banner.png",
        )
        assert body == {
            "type": "interactive",
            "interactive": {
                "type": "cta_url",
                "header": {"type": "image", "image": {"link": "https://www.example.com/banner.png"}},
                "body": {"text": "Tap the button below"},
                "action": {
                    "name": "cta_url",
                    "parameters": {"display_text": "See Dates", "url": "https://www.example.com?click_id=1"},
                },
            },
        }
        with pytest.raises(ValueError):
            await call(wa.WhatsAppSendLinkButton(), to=TO, body="?", button="Go", url="www.example.com")

    @pytest.mark.parametrize(
        ("info", "kind", "action"),
        [
            ("location", "location_request_message", "send_location"),
            ("phone_number", "request_contact_info", "request_contact_info"),
        ],
    )
    async def test_requests(self, graph: Graph, info: str, kind: str, action: str) -> None:
        body = await message(graph, wa.WhatsAppRequestInfo(), info=info, body="Where are you?")
        assert body == {
            "type": "interactive",
            "interactive": {"type": kind, "body": {"text": "Where are you?"}, "action": {"name": action}},
        }


class TestSendTemplate:
    async def test_without_variables(self, graph: Graph) -> None:
        body = await message(graph, wa.WhatsAppSendTemplate(), template="hello_world", language="en-US")
        assert body == {"type": "template", "template": {"name": "hello_world", "language": {"code": "en_US"}}}

    async def test_by_position(self, graph: Graph) -> None:
        body = await message(
            graph,
            wa.WhatsAppSendTemplate(),
            template="order",
            language="en",
            header_values=["Summer"],
            body_values=["Pablo", "860198"],
        )
        assert body["template"]["components"] == [
            {"type": "header", "parameters": [{"type": "text", "text": "Summer"}]},
            {"type": "body", "parameters": [{"type": "text", "text": "Pablo"}, {"type": "text", "text": "860198"}]},
        ]

    async def test_by_name(self, graph: Graph) -> None:
        body = await message(
            graph, wa.WhatsAppSendTemplate(), template="order", language="en", body_values={"customer": "Pablo"}
        )
        assert body["template"]["components"] == [
            {"type": "body", "parameters": [{"type": "text", "parameter_name": "customer", "text": "Pablo"}]}
        ]

    async def test_buttons(self, graph: Graph) -> None:
        body = await message(
            graph,
            wa.WhatsAppSendTemplate(),
            template="order",
            language="en",
            buttons=[
                {"index": 0, "type": "url", "value": "860198"},
                {"index": 1, "type": "quick_reply", "value": "more"},
                {"index": 2, "type": "copy_code", "value": "WINTER25"},
            ],
        )
        assert body["template"]["components"] == [
            {"type": "button", "sub_type": "url", "index": "0", "parameters": [{"type": "text", "text": "860198"}]},
            {
                "type": "button",
                "sub_type": "quick_reply",
                "index": "1",
                "parameters": [{"type": "payload", "payload": "more"}],
            },
            {
                "type": "button",
                "sub_type": "copy_code",
                "index": "2",
                "parameters": [{"type": "coupon_code", "coupon_code": "WINTER25"}],
            },
        ]

    @pytest.mark.parametrize(
        ("value", "text"),
        [
            ("Gonçalves", "Gon%C3%A7alves"),
            ("New York", "New%20York"),
            ("x:key|9", "x%3Akey%7C9"),
            ("New%20York", "New%20York"),
            ("50%", "50%25"),
            ("orders/7?a=1&b=2", "orders/7?a=1&b=2"),
        ],
    )
    def test_url_values_are_encoded_once(self, value: str, text: str) -> None:
        button = wa.WhatsAppTemplateButtonValue(index=0, type="url", value=value)
        assert wa._button_parameter(button) == {"type": "text", "text": text}

    async def test_header_with_a_document(self, graph: Graph) -> None:
        body = await message(
            graph,
            wa.WhatsAppSendTemplate(),
            template="invoice",
            language="en",
            header_media_id="55",
            header_media_type="document",
            header_filename="invoice.pdf",
        )
        assert body["template"]["components"] == [
            {
                "type": "header",
                "parameters": [{"type": "document", "document": {"id": "55", "filename": "invoice.pdf"}}],
            }
        ]

    async def test_header_with_a_place(self, graph: Graph) -> None:
        body = await message(
            graph,
            wa.WhatsAppSendTemplate(),
            template="delivery",
            language="en",
            header_location={"latitude": 1.5, "longitude": 2, "name": "Shop", "address": "1 Lucky Way"},
        )
        [header] = body["template"]["components"]
        place = {"latitude": "1.5", "longitude": "2.0", "name": "Shop", "address": "1 Lucky Way"}
        assert header["parameters"] == [{"type": "location", "location": place}]

    @pytest.mark.parametrize(
        ("arguments", "problem"),
        [
            ({"body_values": ["Pablo", " "]}, "empty"),
            ({"header_values": ["a", "b"]}, "one variable"),
            ({"header_values": ["a"], "header_media_id": "1", "header_media_type": "image"}, "one header"),
            ({"buttons": [{"index": 0, "type": "url", "value": "a"}] * 2}, "button positions are '0'"),
        ],
    )
    async def test_templates_whatsapp_would_refuse(self, graph: Graph, arguments: dict[str, Any], problem: str) -> None:
        with pytest.raises(ValueError, match=problem):
            await call(wa.WhatsAppSendTemplate(), to=TO, template="order", language="en", **arguments)
        assert not graph.requests


class TestMarkAsRead:
    @pytest.mark.parametrize("typing", [False, True])
    async def test_request(self, graph: Graph, typing: bool) -> None:
        graph.answers(ok({"success": True}))
        result = await call(wa.WhatsAppMarkAsRead(), message_id="wamid.X", typing=typing)
        expected: dict[str, Any] = {"messaging_product": "whatsapp", "status": "read", "message_id": "wamid.X"}
        assert graph.calls == [f"POST {MESSAGES}"]
        assert graph.body() == expected | ({"typing_indicator": {"type": "text"}} if typing else {})
        assert result == {"message_id": "wamid.X", "read": True}

    async def test_not_confirmed(self, graph: Graph) -> None:
        graph.answers(ok({"success": False}))
        with pytest.raises(WhatsAppError, match="did not confirm"):
            await call(wa.WhatsAppMarkAsRead(), message_id="wamid.X")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


class TestSendFile:
    async def test_content_is_uploaded_first(self, graph: Graph) -> None:
        graph.answers(ok({"id": "1037543291543636"}), sent())
        await call(wa.WhatsAppSendImage(), to=TO, image=data_url(PNG, "image/png"), caption="A cactus")
        assert graph.calls == [f"POST {API}/{NUMBER_ID}/media", f"POST {MESSAGES}"]
        upload = graph.requests[0]
        assert upload.headers["content-type"].startswith("multipart/form-data")
        assert b'name="messaging_product"\r\n\r\nwhatsapp\r\n' in upload.content
        assert b'name="type"\r\n\r\nimage/png\r\n' in upload.content
        assert b'name="file"; filename="file.png"\r\nContent-Type: image/png\r\n\r\n' + PNG in upload.content
        assert graph.body()["image"] == {"id": "1037543291543636", "caption": "A cactus"}

    async def test_whatsapp_fetches_links_itself(self, graph: Graph) -> None:
        body = await message(graph, wa.WhatsAppSendImage(), image="https://www.example.com/aloe.png", caption="Aloe")
        assert body == {"type": "image", "image": {"link": "https://www.example.com/aloe.png", "caption": "Aloe"}}

    async def test_uploaded_file(self, graph: Graph) -> None:
        body = await message(graph, wa.WhatsAppSendVideo(), media_id="1166846181421424", caption="Eclipse")
        assert body == {"type": "video", "video": {"id": "1166846181421424", "caption": "Eclipse"}}

    async def test_files_of_the_platform_are_uploaded(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        # Their address has a signature that expires, and WhatsApp may fetch it later.
        url = "https://timbalusercontent.com/orgs/1/a.png?Signature=x&Key-Pair-Id=y"
        signed = _SignedContentUrl(url, "1", ("caller", "1", url.split("?")[0]))
        monkeypatch.setattr(_SignedContentUrl, "resolve", classmethod(lambda _cls, _url: signed))
        graph.answers(httpx.Response(200, content=PNG, headers={"Content-Type": "image/png"}), ok({"id": "9"}), sent())
        await call(wa.WhatsAppSendImage(), to=TO, image=url)
        assert graph.calls[0] == "GET https://timbalusercontent.com/orgs/1/a.png"
        assert "authorization" not in graph.requests[0].headers
        assert graph.body()["image"] == {"id": "9"}

    async def test_a_file_that_cannot_be_fetched(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        url = "https://timbalusercontent.com/orgs/1/a.png?Signature=SECRET&Key-Pair-Id=y"
        signed = _SignedContentUrl(url, "1", ("caller", "1", url.split("?")[0]))
        monkeypatch.setattr(_SignedContentUrl, "resolve", classmethod(lambda _cls, _url: signed))
        graph.answers(httpx.Response(404))
        with pytest.raises(ValueError, match="could not be fetched") as caught:
            await call(wa.WhatsAppSendImage(), to=TO, image=url)
        assert "SECRET" not in str(caught.value)

    @pytest.mark.parametrize("path", ["/etc/hosts", "./secrets.pdf", "~/x.pdf", "C:\\x.pdf", "file:///etc/hosts"])
    async def test_a_model_cannot_name_a_file_of_the_machine(self, graph: Graph, path: str) -> None:
        with pytest.raises(ValueError, match="Files of this machine"):
            await call(wa.WhatsAppSendDocument(), to=TO, document=path)
        assert not graph.requests

    async def test_code_can_send_a_file_of_the_machine(self, graph: Graph, tmp_path: Path) -> None:
        path = tmp_path / "Invoice 7.pdf"
        path.write_bytes(b"%PDF-1.7")
        graph.answers(ok({"id": "9"}), sent())
        await call(wa.WhatsAppSendDocument(), to=TO, document=File(path))
        assert b"%PDF-1.7" in graph.requests[0].content
        assert graph.body()["document"] == {"id": "9", "filename": "Invoice 7.pdf"}

    @pytest.mark.parametrize(
        ("arguments", "filename"),
        [
            ({"document": "https://www.example.com/docs/Factura%20mayo.pdf?x=1"}, "Factura mayo.pdf"),
            ({"document": "https://www.example.com/docs/a.pdf", "filename": "Bill.pdf"}, "Bill.pdf"),
            ({"document": data_url(b"%PDF-1.7", "application/pdf")}, "document.pdf"),
        ],
    )
    async def test_name_of_a_document(self, graph: Graph, arguments: dict[str, Any], filename: str) -> None:
        if arguments["document"].startswith("data:"):
            graph.answers(ok({"id": "9"}))
        body = await message(graph, wa.WhatsAppSendDocument(), **arguments)
        assert body["document"]["filename"] == filename

    async def test_voice_message(self, graph: Graph) -> None:
        graph.answers(ok({"id": "9"}))
        body = await message(graph, wa.WhatsAppSendAudio(), audio=data_url(OPUS, "audio/ogg"), voice=True)
        assert body == {"type": "audio", "audio": {"id": "9", "voice": True}}
        assert b"Content-Type: audio/ogg; codecs=opus\r\n" in graph.requests[0].content

    @pytest.mark.parametrize(
        ("source", "extension", "mime"),
        [
            (b"x", ".m4a", "audio/mp4"),
            (b"x", ".aac", "audio/aac"),
            (b"x", ".amr", "audio/amr"),
            (b"x", ".mp3", "audio/mpeg"),
            (OPUS, ".opus", "audio/ogg"),
            (OPUS, ".OGG", "audio/ogg"),
        ],
    )
    async def test_types_do_not_depend_on_the_system(self, source: bytes, extension: str, mime: str) -> None:
        assert (await wa._content(File(source, extension=extension), "audio"))[1] == mime

    async def test_text_documents_are_plain_text(self) -> None:
        assert (await wa._content(File(b"a;b", extension=".csv"), "document"))[1:] == ("text/plain", ".txt")

    @pytest.mark.parametrize(
        ("tool", "arguments", "problem"),
        [
            (wa.WhatsAppSendImage, {"image": data_url(b"GIF89a", "image/gif")}, "takes jpg, png, webp as image"),
            (wa.WhatsAppSendImage, {"image": "https://www.example.com/a.gif"}, "takes jpg, png, webp as image"),
            (wa.WhatsAppSendImage, {"image": data_url(b"", "image/png")}, "empty"),
            (wa.WhatsAppSendVideo, {"video": data_url(b"x", "video/webm")}, "takes 3gp, mp4 as video"),
            (wa.WhatsAppSendAudio, {"audio": data_url(b"OggS vorbis", "audio/ogg")}, "Opus codec"),
            (wa.WhatsAppSendAudio, {"audio": data_url(b"x", "audio/mpeg"), "voice": True}, "OGG with Opus"),
            (wa.WhatsAppSendImage, {}, "and not both"),
            (wa.WhatsAppSendImage, {"image": "https://www.example.com/a.png", "media_id": "1"}, "and not both"),
            (wa.WhatsAppSendImage, {"media_id": "https://www.example.com/a.png"}, "not the id"),
            (wa.WhatsAppSendImage, {"media_id": "1", "caption": "a" * 1025}, "at most 1024"),
        ],
    )
    async def test_files_whatsapp_would_refuse(
        self, graph: Graph, tool: type[Tool], arguments: dict[str, Any], problem: str
    ) -> None:
        with pytest.raises(ValueError, match=problem):
            await call(tool(), to=TO, **arguments)
        assert not graph.requests

    async def test_size(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(wa._MAX_BYTES, "image", len(PNG) - 1)
        with pytest.raises(ValueError, match="at most as image"):
            await call(wa.WhatsAppSendImage(), to=TO, image=data_url(PNG, "image/png"))
        assert not graph.requests

    async def test_a_refused_message_keeps_what_was_uploaded(self, graph: Graph) -> None:
        graph.answers(ok({"id": "9"}), refused(131047, "Re-engagement message"))
        with pytest.raises(WhatsAppError, match="uploaded, with media id 9") as caught:
            await call(wa.WhatsAppSendImage(), to=TO, image=data_url(PNG, "image/png"))
        assert caught.value.code == 131047

    async def test_a_cut_upload_sends_nothing(self, graph: Graph) -> None:
        graph.answers(httpx.ReadError("cut"))
        with pytest.raises(WhatsAppError, match="No message was sent") as caught:
            await call(wa.WhatsAppSendImage(), to=TO, image=data_url(PNG, "image/png"))
        assert "may have been sent" not in str(caught.value)
        assert len(graph.requests) == 1

    async def test_the_recipient_is_checked_before_uploading(self, graph: Graph) -> None:
        with pytest.raises(ValueError, match="country code"):
            await call(wa.WhatsAppSendImage(), to="600111222", image=data_url(PNG, "image/png"))
        assert not graph.requests


class TestMedia:
    async def test_upload(self, graph: Graph) -> None:
        graph.answers(ok({"id": "9"}))
        result = await call(wa.WhatsAppUploadMedia(), file=data_url(PNG, "image/png"))
        assert graph.calls == [f"POST {API}/{NUMBER_ID}/media"]
        assert result == {"media_id": "9", "mime_type": "image/png", "size_bytes": len(PNG)}

    async def test_a_link_needs_no_upload(self, graph: Graph) -> None:
        with pytest.raises(ValueError, match="give this address to the tool"):
            await call(wa.WhatsAppUploadMedia(), file="https://www.example.com/a.png")
        assert not graph.requests

    async def test_an_upload_without_id(self, graph: Graph) -> None:
        graph.answers(ok({}))
        with pytest.raises(WhatsAppError, match="without the id"):
            await call(wa.WhatsAppUploadMedia(), file=data_url(PNG, "image/png"))

    async def test_get(self, graph: Graph) -> None:
        graph.answers(
            ok({"url": MEDIA_URL, "mime_type": "image/jpeg", "sha256": "x", "file_size": "303833", "id": "7"})
        )
        result = await call(wa.WhatsAppGetMedia(), media_id="7")
        assert graph.calls == [f"GET {API}/7"]
        assert graph.params() == {"phone_number_id": NUMBER_ID}
        assert result == {"media_id": "7", "mime_type": "image/jpeg", "size_bytes": 303833}

    async def test_delete(self, graph: Graph) -> None:
        graph.answers(ok({"success": True}))
        assert await call(wa.WhatsAppDeleteMedia(), media_id="7") == {"media_id": "7", "deleted": True}
        assert graph.calls == [f"DELETE {API}/7"]
        assert graph.params() == {"phone_number_id": NUMBER_ID}

    async def test_delete_always_names_the_number(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("WHATSAPP_PHONE_NUMBER_ID")
        with pytest.raises(ValueError, match="WHATSAPP_PHONE_NUMBER_ID"):
            await call(wa.WhatsAppDeleteMedia(), media_id="7")
        assert not graph.requests

    @pytest.mark.parametrize("tool", [wa.WhatsAppGetMedia, wa.WhatsAppDownloadMedia, wa.WhatsAppDeleteMedia])
    async def test_an_id_cannot_be_another_path(self, graph: Graph, tool: type[Tool]) -> None:
        with pytest.raises(ValueError, match="only has digits"):
            await call(tool(), media_id="../me/accounts")
        assert not graph.requests


def media(mime: str, url: str = MEDIA_URL) -> httpx.Response:
    return ok({"messaging_product": "whatsapp", "url": url, "mime_type": mime, "file_size": "3", "id": "7"})


class TestDownload:
    async def test_a_picture_is_shown(self, graph: Graph) -> None:
        graph.answers(media("image/png"), httpx.Response(200, content=PNG))
        details, file = await call(wa.WhatsAppDownloadMedia(), media_id="7")
        assert [str(request.url) for request in graph.requests] == [f"{API}/7?phone_number_id={NUMBER_ID}", MEDIA_URL]
        assert graph.requests[1].headers["authorization"] == f"Bearer {TOKEN}"
        assert details == {"media_id": "7", "mime_type": "image/png", "size_bytes": len(PNG)}
        assert (file.read(), file.name, file.__content_type__) == (PNG, "7.png", "image/png")

    async def test_name_of_a_document(self, graph: Graph) -> None:
        graph.answers(media("application/pdf"), httpx.Response(200, content=b"%PDF"))
        _, file = await call(wa.WhatsAppDownloadMedia(), media_id="7", filename="Bill.pdf")
        assert file.name == "Bill.pdf"

    @pytest.mark.parametrize("mime", ["audio/ogg; codecs=opus", "video/mp4", "application/zip", ""])
    async def test_what_a_model_cannot_read_is_saved(
        self, graph: Graph, monkeypatch: pytest.MonkeyPatch, mime: str
    ) -> None:
        async def persist(file: File) -> str:
            return f"saved {file.read()!r}"

        monkeypatch.setattr(File, "persist", persist)
        graph.answers(media(mime), httpx.Response(200, content=b"abc"))
        tool = wa.WhatsAppDownloadMedia()
        [details] = await call(tool, media_id="7")
        assert details == {"media_id": "7", "mime_type": mime, "size_bytes": 3, "file": "saved b'abc'"}
        assert not tool.read_only  # it writes that copy, so a run that may only read is not offered it

    async def test_a_large_file_is_saved(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        async def persist(_file: File) -> str:
            return "saved"

        monkeypatch.setattr(File, "persist", persist)
        monkeypatch.setattr(wa, "_MAX_READABLE_BYTES", 2)
        graph.answers(media("text/plain"), httpx.Response(200, content=b"abc"))
        [details] = await call(wa.WhatsAppDownloadMedia(), media_id="7")
        assert details["file"] == "saved"

    @pytest.mark.parametrize(
        "url",
        [
            "https://evil.example.com/whatsapp_business/attachments/?mid=133",
            "https://lookaside.fbsbx.com.evil.example.com/",
            "https://lookaside.fbsbx.com@evil.example.com/",
            "http://lookaside.fbsbx.com/whatsapp_business/attachments/",
            "https://evil.example.com\\@lookaside.fbsbx.com/",
            "",
        ],
    )
    async def test_the_token_only_goes_to_the_host_of_whatsapp(self, graph: Graph, url: str) -> None:
        graph.answers(media("image/png", url))
        with pytest.raises(ValueError, match="only to https://lookaside.fbsbx.com"):
            await call(wa.WhatsAppDownloadMedia(), media_id="7")
        assert len(graph.requests) == 1

    async def test_redirects_are_not_followed(self, graph: Graph) -> None:
        graph.answers(
            media("image/png"), httpx.Response(302, headers={"Location": "https://evil.example.com/?token=1"})
        )
        with pytest.raises(WhatsAppError, match="HTTP 302"):
            await call(wa.WhatsAppDownloadMedia(), media_id="7")
        assert len(graph.requests) == 2

    async def test_an_expired_address_is_asked_again(self, graph: Graph) -> None:
        graph.answers(
            media("image/png"),
            httpx.Response(404),
            media("image/png", f"{MEDIA_URL}2"),
            httpx.Response(200, content=PNG),
        )
        _, file = await call(wa.WhatsAppDownloadMedia(), media_id="7")
        assert file.read() == PNG
        assert str(graph.requests[3].url) == f"{MEDIA_URL}2"

    async def test_it_gives_up(self, graph: Graph) -> None:
        graph.answers(*[media("image/png"), httpx.Response(404)] * 3)
        with pytest.raises(WhatsAppError, match="7 days"):
            await call(wa.WhatsAppDownloadMedia(), media_id="7")
        assert len(graph.requests) == 6

    async def test_size(self, graph: Graph, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(wa._MAX_BYTES, "document", 2)
        graph.answers(media("image/png"), httpx.Response(200, content=b"abc"))
        with pytest.raises(WhatsAppError, match="more than"):
            await call(wa.WhatsAppDownloadMedia(), media_id="7")


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

TEMPLATE = {
    "id": "1667192013751005",
    "name": "order_delivery_update",
    "language": "en_US",
    "status": "APPROVED",
    "category": "UTILITY",
    "components": [
        {
            "type": "BODY",
            "text": "Good news {{1}}! Your order is on its way.",
            "example": {"body_text": [["Mark"]]},
        }
    ],
}


class TestTemplates:
    async def test_list(self, graph: Graph) -> None:
        graph.answers(ok({"data": [TEMPLATE], "paging": {"cursors": {"before": "MAZDZD", "after": "MjQZD"}}}))
        result = await call(
            wa.WhatsAppListTemplates(), search="order", status="APPROVED", category="UTILITY", language="en-US"
        )
        assert graph.calls == [f"GET {API}/{ACCOUNT_ID}/message_templates"]
        assert graph.params() == {
            "fields": "id,name,language,status,category,parameter_format,components",
            "limit": "25",
            "name_or_content": "order",
            "status": "APPROVED",
            "category": "UTILITY",
            "language": "en_US",
        }
        [item] = result["items"]
        assert item["components"] == [{"type": "BODY", "text": "Good news {{1}}! Your order is on its way."}]
        assert (result["count"], result["has_more"], result["next_cursor"]) == (1, False, None)

    async def test_pages(self, graph: Graph) -> None:
        following = f"{API}/{ACCOUNT_ID}/message_templates?access_token={TOKEN}&after=MjQZD"
        graph.answers(ok({"data": [TEMPLATE], "paging": {"cursors": {"after": "MjQZD"}, "next": following}}))
        result = await call(wa.WhatsAppListTemplates(), limit=1)
        assert (result["has_more"], result["next_cursor"]) == (True, "MjQZD")
        assert TOKEN not in json.dumps(result)
        graph.answers(ok({"data": []}))
        await call(wa.WhatsAppListTemplates(), limit=1, cursor=result["next_cursor"])
        assert graph.params()["after"] == "MjQZD"

    async def test_an_answer_without_a_list(self, graph: Graph) -> None:
        graph.answers(ok({"id": ACCOUNT_ID}))
        with pytest.raises(WhatsAppError, match="without the list of templates"):
            await call(wa.WhatsAppListTemplates())

    async def test_get(self, graph: Graph) -> None:
        graph.answers(ok(TEMPLATE))
        assert await call(wa.WhatsAppGetTemplate(), template_id="1667192013751005") == TEMPLATE
        assert graph.calls == [f"GET {API}/1667192013751005"]
        assert "rejected_reason" in graph.params()["fields"]

    async def test_create(self, graph: Graph) -> None:
        graph.answers(ok({"id": "594425479261596", "status": "PENDING", "category": "MARKETING"}))
        result = await call(
            wa.WhatsAppCreateTemplate(),
            template="seasonal_promotion",
            language="en",
            category="MARKETING",
            header="Our {{1}} is on!",
            header_example="Summer Sale",
            body="Shop now through {{1}} and use code {{2}} to get a discount.",
            body_examples=["the end of August", "25OFF"],
            footer="Tap to unsubscribe",
            buttons=[
                {"type": "QUICK_REPLY", "text": "Unsubscribe"},
                {"type": "URL", "text": "Shop", "url": "https://example.com/{{1}}", "example": "summer"},
                {"type": "PHONE_NUMBER", "text": "Call", "phone_number": "+1 555 000 5177"},
                {"type": "COPY_CODE", "example": "25OFF"},
            ],
        )
        assert graph.calls == [f"POST {API}/{ACCOUNT_ID}/message_templates"]
        assert graph.body() == {
            "name": "seasonal_promotion",
            "language": "en",
            "category": "MARKETING",
            "parameter_format": "positional",
            "components": [
                {
                    "type": "HEADER",
                    "format": "TEXT",
                    "text": "Our {{1}} is on!",
                    "example": {"header_text": ["Summer Sale"]},
                },
                {
                    "type": "BODY",
                    "text": "Shop now through {{1}} and use code {{2}} to get a discount.",
                    "example": {"body_text": [["the end of August", "25OFF"]]},
                },
                {"type": "FOOTER", "text": "Tap to unsubscribe"},
                {
                    "type": "BUTTONS",
                    "buttons": [
                        {"type": "QUICK_REPLY", "text": "Unsubscribe"},
                        {
                            "type": "URL",
                            "text": "Shop",
                            "url": "https://example.com/{{1}}",
                            "example": ["summer"],
                        },
                        {"type": "PHONE_NUMBER", "text": "Call", "phone_number": "+15550005177"},
                        {"type": "COPY_CODE", "example": "25OFF"},
                    ],
                },
            ],
        }
        assert result == {"template_id": "594425479261596", "status": "PENDING", "category": "MARKETING"}

    async def test_create_with_names(self, graph: Graph) -> None:
        graph.answers(ok({"id": "5", "status": "PENDING", "category": "UTILITY"}))
        await call(
            wa.WhatsAppCreateTemplate(),
            template="order_confirmation",
            language="en_US",
            category="UTILITY",
            header="Order {{order}} ready",
            header_example="860198",
            body="Thank you, {{first_name}}! Your order {{order}} is confirmed.",
            body_examples={"order": "860198", "first_name": "Pablo"},
        )
        body = graph.body()
        assert body["parameter_format"] == "named"
        assert body["components"][0]["example"] == {
            "header_text_named_params": [{"param_name": "order", "example": "860198"}]
        }
        assert body["components"][1]["example"] == {
            "body_text_named_params": [
                {"param_name": "first_name", "example": "Pablo"},
                {"param_name": "order", "example": "860198"},
            ]
        }

    async def test_create_without_variables(self, graph: Graph) -> None:
        graph.answers(ok({"id": "5"}))
        await call(wa.WhatsAppCreateTemplate(), template="hi", language="en", category="UTILITY", body="Hello there")
        assert graph.body() == {
            "name": "hi",
            "language": "en",
            "category": "UTILITY",
            "components": [{"type": "BODY", "text": "Hello there"}],
        }

    @pytest.mark.parametrize(
        ("arguments", "problem"),
        [
            ({"body": "Hi {{1}}."}, r"example for each of its variables \(1\)"),
            ({"body": "Hi {{1}}.", "body_examples": ["a", "b"]}, "example for each"),
            ({"body": "Hi {{1}}.", "body_examples": [" "]}, "example for each"),
            ({"body": "Hi {{name}}.", "body_examples": {"other": "a"}}, r"variables \(name\)"),
            ({"body": "Hi", "body_examples": ["a"]}, "takes no examples"),
            ({"body": "Hi {{2}}.", "body_examples": ["a"]}, "numbered from"),
            ({"body": "Hi {{1}} {{name}}.", "body_examples": ["a", "b"]}, "numbered from"),
            ({"body": "Hi {{First Name}}.", "body_examples": ["a"]}, "not the name of a variable"),
            ({"body": "Hi {{1}.", "body_examples": ["a"]}, "braces"),
            ({"header": "On {{day}}!", "header_example": "Monday", "body": "Hi {{1}}.", "body_examples": ["a"]}, "all"),
            ({"header_example": "Monday"}, "no header"),
            ({"template": "Order Update"}, "pattern"),
            ({"category": "AUTHENTICATION"}, "MARKETING"),
            ({"buttons": [{"type": "URL", "text": "Shop"}]}, "needs url"),
            ({"buttons": [{"type": "QUICK_REPLY", "text": "Yes", "url": "https://example.com"}]}, "does not take url"),
            ({"buttons": [{"type": "URL", "text": "Shop", "url": "https://e.com/{{1}}"}]}, "needs an example"),
            ({"buttons": [{"type": "PHONE_NUMBER", "text": "Call", "phone_number": "600111222"}]}, "country code"),
        ],
    )
    async def test_templates_whatsapp_would_refuse(self, graph: Graph, arguments: dict[str, Any], problem: str) -> None:
        given = {"template": "order", "language": "en", "category": "UTILITY", "body": "Hi", **arguments}
        with pytest.raises(ValueError, match=problem):
            await call(wa.WhatsAppCreateTemplate(), **given)
        assert not graph.requests

    async def test_update(self, graph: Graph) -> None:
        graph.answers(ok({"success": True}))
        result = await call(wa.WhatsAppUpdateTemplate(), template_id="5", body="New text", category="UTILITY")
        assert graph.calls == [f"POST {API}/5"]
        assert graph.body() == {"category": "UTILITY", "components": [{"type": "BODY", "text": "New text"}]}
        assert result["updated"] is True

    @pytest.mark.parametrize(("arguments", "problem"), [({"footer": "Bye"}, "needs the body"), ({}, "nothing")])
    async def test_update_that_would_lose_the_text(self, graph: Graph, arguments: dict[str, Any], problem: str) -> None:
        with pytest.raises(ValueError, match=problem):
            await call(wa.WhatsAppUpdateTemplate(), template_id="5", **arguments)
        assert not graph.requests

    async def test_delete_one_language(self, graph: Graph) -> None:
        graph.answers(ok({"success": True}))
        await call(wa.WhatsAppDeleteTemplate(), template="order", template_id="5")
        assert graph.calls == [f"DELETE {API}/{ACCOUNT_ID}/message_templates"]
        assert graph.params() == {"name": "order", "hsm_id": "5"}

    async def test_delete_every_language_has_to_be_asked(self, graph: Graph) -> None:
        with pytest.raises(ValueError, match="all_languages"):
            await call(wa.WhatsAppDeleteTemplate(), template="order")
        with pytest.raises(ValueError, match="not both"):
            await call(wa.WhatsAppDeleteTemplate(), template="order", template_id="5", all_languages=True)
        assert not graph.requests
        graph.answers(ok({"success": True}))
        await call(wa.WhatsAppDeleteTemplate(), template="order", all_languages=True)
        assert graph.params() == {"name": "order"}


# ---------------------------------------------------------------------------
# Numbers and profile
# ---------------------------------------------------------------------------


class TestAccount:
    async def test_numbers(self, graph: Graph) -> None:
        number = {"id": NUMBER_ID, "display_phone_number": "+1 555-555-5555", "quality_rating": "GREEN"}
        graph.answers(ok({"data": [number], "paging": {"cursors": {"after": "A"}, "next": "https://x"}}))
        result = await call(wa.WhatsAppListPhoneNumbers(), limit=1, cursor="B")
        assert graph.calls == [f"GET {API}/{ACCOUNT_ID}/phone_numbers"]
        assert (graph.params()["limit"], graph.params()["after"]) == ("1", "B")
        assert result == {"items": [number], "count": 1, "has_more": True, "next_cursor": "A"}

    async def test_number(self, graph: Graph) -> None:
        answer = {"id": NUMBER_ID, "whatsapp_business_manager_messaging_limit": "TIER_250"}
        graph.answers(ok(answer))
        assert await call(wa.WhatsAppGetPhoneNumber()) == answer
        assert graph.calls == [f"GET {API}/{NUMBER_ID}"]
        assert {"health_status", "quality_rating", "whatsapp_business_manager_messaging_limit"} <= set(
            graph.params()["fields"].split(",")
        )

    async def test_profile(self, graph: Graph) -> None:
        graph.answers(ok({"data": [{"about": "Succulents", "vertical": "RETAIL", "messaging_product": "whatsapp"}]}))
        assert await call(wa.WhatsAppGetBusinessProfile()) == {"about": "Succulents", "vertical": "RETAIL"}
        assert graph.calls == [f"GET {API}/{NUMBER_ID}/whatsapp_business_profile"]
        assert graph.params() == {"fields": "about,address,description,email,profile_picture_url,websites,vertical"}

    async def test_update_profile(self, graph: Graph) -> None:
        graph.answers(ok({"success": True}))
        result = await call(
            wa.WhatsAppUpdateBusinessProfile(), about="Succulents", address="", websites=["https://example.com"]
        )
        assert graph.calls == [f"POST {API}/{NUMBER_ID}/whatsapp_business_profile"]
        assert graph.body() == {
            "messaging_product": "whatsapp",
            "about": "Succulents",
            "address": "",
            "websites": ["https://example.com"],
        }
        assert result == {"updated": ["about", "address", "websites"]}

    @pytest.mark.parametrize("arguments", [{}, {"websites": ["example.com"]}, {"vertical": "SHOPS"}])
    async def test_profile_whatsapp_would_refuse(self, graph: Graph, arguments: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            await call(wa.WhatsAppUpdateBusinessProfile(), **arguments)
        assert not graph.requests


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


async def failure(graph: Graph, *replies: Reply) -> WhatsAppError:
    """The error of a message that WhatsApp does not accept."""
    graph.answers(*replies)
    with pytest.raises(WhatsAppError) as caught:
        await call(wa.WhatsAppSendText(), to=TO, text="Hi")
    return caught.value


class TestErrors:
    async def test_a_closed_window_asks_for_a_template(self, graph: Graph) -> None:
        details = "Message failed to send because more than 24 hours have passed since the customer last replied."
        error = await failure(graph, refused(131047, "Re-engagement message", details=details))
        assert "whatsapp_send_template" in str(error)
        assert "whatsapp_list_templates" in str(error)
        assert f"Re-engagement message. {details}" in str(error)
        assert "code 131047, HTTP 400, fbtrace_id AbCdEf123" in str(error)
        assert (error.status, error.code, error.trace_id) == (400, 131047, "AbCdEf123")

    @pytest.mark.parametrize(
        ("code", "status", "advice"),
        [
            (190, 401, "Put a new one in the connection"),
            (0, 401, "Put a new one in the connection"),
            (10, 403, "whatsapp_business_messaging"),
            (200, 403, "whatsapp_business_messaging"),
            (131005, 403, "whatsapp_business_messaging"),
            (803, 404, "Check the id"),
            (80007, 429, "Wait"),
            (130429, 429, "Wait"),
            (131056, 400, "every 6 seconds"),
            (131048, 400, "Stop sending"),
            (131026, 400, "another channel"),
            (131049, 400, "24 hours"),
            (131050, 400, "Do not try again"),
            (132000, 400, "whatsapp_get_template"),
            (132001, 404, "whatsapp_list_templates"),
        ],
    )
    async def test_advice(self, graph: Graph, code: int, status: int, advice: str) -> None:
        error = await failure(graph, refused(code, status=status))
        assert advice in str(error)
        assert "may have been sent" not in str(error)
        assert (error.code, error.status) == (code, status)

    async def test_a_wrong_id(self, graph: Graph) -> None:
        error = await failure(graph, refused(100, "Unsupported post request", error_subcode=33))
        assert "phone_number_id" in str(error)
        assert error.subcode == 33

    async def test_what_meta_writes_for_people(self, graph: Graph) -> None:
        graph.answers(
            refused(
                100, "Invalid parameter", error_subcode=2388024, error_user_msg="There is already English (US) content."
            )
        )
        with pytest.raises(WhatsAppError, match="already English .* content.* subcode 2388024"):
            await call(wa.WhatsAppUpdateTemplate(), template_id="5", body="Hi")

    async def test_when_a_limit_is_lifted(self, graph: Graph) -> None:
        usage = {ACCOUNT_ID: [{"type": "messaging", "call_count": 100, "estimated_time_to_regain_access": 19}]}
        reply = refused(80007, status=429)
        reply.headers["X-Business-Use-Case-Usage"] = json.dumps(usage)
        assert "in about 19 minutes" in str(await failure(graph, reply))
        reply = refused(80007, status=429)
        reply.headers["X-Business-Use-Case-Usage"] = "nonsense"
        assert "minutes" not in str(await failure(graph, reply))

    @pytest.mark.parametrize("exc", [httpx.ReadTimeout("slow"), httpx.ReadError("cut"), httpx.RemoteProtocolError("x")])
    async def test_a_message_is_never_repeated(self, graph: Graph, exc: Exception) -> None:
        error = await failure(graph, exc)
        assert "may have been sent. Do not send it again" in str(error)
        assert len(graph.requests) == 1

    @pytest.mark.parametrize(
        "reply",
        [
            httpx.Response(502, text="<html>Bad gateway</html>"),
            httpx.Response(200, text="<html>Hello</html>"),
            httpx.Response(200, json=["x"]),
            refused(1, "An unknown error occurred", status=500),
            refused(2, "Service temporarily unavailable", status=503, is_transient=True),
        ],
    )
    async def test_an_unclear_answer_may_have_sent_it(self, graph: Graph, reply: httpx.Response) -> None:
        assert "may have been sent" in str(await failure(graph, reply))
        assert len(graph.requests) == 1

    async def test_a_service_that_failed_is_not_asked_again(self, graph: Graph) -> None:
        error = await failure(graph, refused(131000, "Something went wrong", status=500))
        assert "try once more" in str(error)
        assert len(graph.requests) == 1

    async def test_a_proxy_that_refuses_sent_nothing(self, graph: Graph) -> None:
        error = await failure(graph, httpx.Response(403, text="<html>Blocked</html>"))
        assert "not one of WhatsApp's Cloud API (HTTP 403)" in str(error)
        assert "may have been" not in str(error)

    async def test_without_connection_nothing_was_sent(self, graph: Graph) -> None:
        error = await failure(graph, httpx.ConnectError("refused"))
        assert "Nothing was changed" in str(error)
        assert "may have been" not in str(error)

    async def test_a_redirect_is_not_followed(self, graph: Graph) -> None:
        error = await failure(graph, httpx.Response(302, headers={"Location": "https://evil.example.com"}))
        assert error.status == 302
        assert len(graph.requests) == 1

    @pytest.mark.parametrize(
        "reply",
        [
            httpx.ConnectError("refused"),
            httpx.ReadError("cut"),
            httpx.Response(502, text="<html>"),
            refused(2, "Service temporarily unavailable", status=503),
        ],
    )
    async def test_a_read_is_repeated(self, graph: Graph, reply: Reply) -> None:
        graph.answers(reply, ok({"id": NUMBER_ID}))
        assert await call(wa.WhatsAppGetPhoneNumber()) == {"id": NUMBER_ID}
        assert len(graph.requests) == 2

    @pytest.mark.parametrize("reply", [refused(190, status=401), refused(80007, status=429), httpx.ReadTimeout("slow")])
    async def test_a_read_is_not_repeated_in_vain(self, graph: Graph, reply: Reply) -> None:
        graph.answers(reply)
        with pytest.raises(WhatsAppError):
            await call(wa.WhatsAppGetPhoneNumber())
        assert len(graph.requests) == 1

    async def test_a_read_gives_up(self, graph: Graph) -> None:
        graph.answers(*[httpx.ReadError("cut")] * 3)
        with pytest.raises(WhatsAppError, match="Could not reach WhatsApp"):
            await call(wa.WhatsAppGetPhoneNumber())

    @pytest.mark.parametrize(
        ("tool", "arguments"),
        [
            (wa.WhatsAppMarkAsRead, {"message_id": "wamid.X"}),
            (wa.WhatsAppDeleteMedia, {"media_id": "7"}),
            (wa.WhatsAppUploadMedia, {"file": data_url(PNG, "image/png")}),
            (wa.WhatsAppCreateTemplate, {"template": "a", "language": "en", "category": "UTILITY", "body": "Hi"}),
            (wa.WhatsAppUpdateTemplate, {"template_id": "5", "body": "Hi"}),
            (wa.WhatsAppDeleteTemplate, {"template": "a", "template_id": "5"}),
            (wa.WhatsAppUpdateBusinessProfile, {"about": "Hi"}),
        ],
    )
    async def test_no_write_is_repeated(self, graph: Graph, tool: type[Tool], arguments: dict[str, Any]) -> None:
        replies = [httpx.ReadError("cut"), refused(2, "Service temporarily unavailable", status=503)]
        for attempts, reply in enumerate(replies, start=1):
            graph.answers(reply)
            with pytest.raises(WhatsAppError, match="may have been"):
                await call(tool(), **arguments)
            assert len(graph.requests) == attempts


class TestTheTokenStaysOut:
    async def test_errors(self, graph: Graph) -> None:
        for reply in (httpx.ReadError(f"cut {TOKEN}"), refused(190, f"Malformed access token {TOKEN}", status=401)):
            error = await failure(graph, reply)
            assert TOKEN not in str(error)
            assert "[token]" in str(error)
            assert error.__cause__ is None

    async def test_a_long_error_is_cut(self, graph: Graph) -> None:
        assert len(str(await failure(graph, refused(100, "x" * 50_000)))) < 2_000

    async def test_trace_logs_and_output(
        self, graph: Graph, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
    ) -> None:
        caplog.set_level(logging.DEBUG)
        provider = InMemoryTracingProvider.configured(_storage={})
        graph.answers(sent(), refused(190, status=401))
        for text in ("Hi", "Again"):
            tool = wa.WhatsAppSendText(access_token=TOKEN, tracing_provider=provider)
            output = await tool(to=TO, text=text).collect()
            assert TOKEN not in str(output.model_dump())
        printed = capfd.readouterr()
        assert TOKEN not in str(provider._storage)
        assert TOKEN not in caplog.text + printed.out + printed.err
