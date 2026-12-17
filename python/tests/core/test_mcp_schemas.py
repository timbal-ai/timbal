"""Exercise the real SDK's result hook without opening a transport."""

import pytest
from jsonschema.validators import validator_for
from mcp import ClientSession
from mcp.types import CallToolResult
from timbal.core.mcp_schemas import _TOOL_LISTING_IDS, _keep_tool_results


def reply(value):
    return CallToolResult(content=[], structuredContent={"n": value})


def instrument_checks(monkeypatch):
    cls = validator_for({})
    original = cls.check_schema
    checks = []

    def check(schema, *args, **kwargs):
        checks.append(schema)
        return original(schema, *args, **kwargs)

    monkeypatch.setattr(cls, "check_schema", staticmethod(check))
    return checks


async def test_only_called_tools_pay_for_schema_checks_and_sessions_do_not_share_them(monkeypatch):
    checks = instrument_checks(monkeypatch)
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    for index in (1, 2):
        session = ClientSession(None, None)
        session._tool_output_schemas.update({str(i): schema for i in range(1024)})
        stop = _keep_tool_results(session)
        try:
            assert len(checks) == index - 1
            for i in range(10):
                await session._validate_tool_result("1023", reply(i))
            assert len(checks) == index
            with pytest.raises(RuntimeError, match="Invalid structured content returned by tool 1023"):
                await session._validate_tool_result("1023", reply(False))
            with pytest.raises(RuntimeError, match="did not return structured content"):
                await session._validate_tool_result("1023", CallToolResult(content=[]))
            assert len(checks) == index
        finally:
            stop()
        assert not session._timbal_listed_schemas.checked


async def test_nested_edit_and_last_duplicate_definition_recheck_schema(monkeypatch):
    checks = instrument_checks(monkeypatch)
    session = ClientSession(None, None)
    rule = {"const": True}
    schema = {"properties": {"n": rule}}
    session._tool_output_schemas["lookup"] = schema
    stop = _keep_tool_results(session)
    try:
        await session._validate_tool_result("lookup", reply(True))
        rule["const"] = 1  # True == 1 in Python, distinct in JSON Schema.
        await session._validate_tool_result("lookup", reply(1))
        assert len(checks) == 2
        with pytest.raises(RuntimeError, match="Invalid structured content"):
            await session._validate_tool_result("lookup", reply(True))

        catalog = session._timbal_listed_schemas
        catalog.changed()
        replacement = {"properties": {"n": {"type": "string"}}}
        catalog.publish(next(_TOOL_LISTING_IDS), {"lookup": [schema, replacement]}, complete=True)
        await session._validate_tool_result("lookup", reply("ok"))
        assert len(checks) == 3
        with pytest.raises(RuntimeError, match="Invalid structured content"):
            await session._validate_tool_result("lookup", reply(1))
        catalog.publish(next(_TOOL_LISTING_IDS), {"lookup": [None]}, complete=True)
        await session._validate_tool_result("lookup", CallToolResult(content=[]))
    finally:
        stop()


async def test_invalid_schema_never_counts_as_checked():
    session = ClientSession(None, None)
    schema = {"type": "object"}
    session._tool_output_schemas["lookup"] = schema
    stop = _keep_tool_results(session)
    try:
        await session._validate_tool_result("lookup", reply(1))
        schema["type"] = "invalid"
        for _ in range(2):
            with pytest.raises(RuntimeError, match="Invalid schema for tool lookup"):
                await session._validate_tool_result("lookup", reply(1))
    finally:
        stop()


async def test_repeated_errors_match_the_sdk_for_draft_specific_local_references():
    session = ClientSession(None, None)
    session._tool_output_schemas["lookup"] = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "definitions": {"number": {"type": "integer", "minimum": 1}},
        "properties": {"n": {"$ref": "#/definitions/number"}},
    }
    sdk = session._validate_tool_result
    stop = _keep_tool_results(session)
    try:
        await session._validate_tool_result("lookup", reply(7))
        for value in (0, "wrong", False):
            with pytest.raises(RuntimeError) as expected:
                await sdk("lookup", reply(value))
            with pytest.raises(RuntimeError) as actual:
                await session._validate_tool_result("lookup", reply(value))
            assert str(actual.value) == str(expected.value)
    finally:
        stop()


async def test_custom_session_remains_in_charge_of_every_reply():
    calls = []

    class StrictSession(ClientSession):
        async def _validate_tool_result(self, name, _result):
            calls.append(name)
            if len(calls) > 1:
                raise RuntimeError("custom policy")

    session = StrictSession(None, None)
    session._tool_output_schemas["lookup"] = {"type": "object"}
    stop = _keep_tool_results(session)
    try:
        await session._validate_tool_result("lookup", reply(7))
        with pytest.raises(RuntimeError, match="custom policy"):
            await session._validate_tool_result("lookup", reply(7))
        assert calls == ["lookup", "lookup"]
    finally:
        stop()
