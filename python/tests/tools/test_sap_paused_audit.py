"""SAP selections must survive validation and approval gates without retaining business inputs."""

import pytest
from mcp import types
from pydantic import BaseModel
from timbal import Agent, Workflow
from timbal.core.test_model import TestModel
from timbal.state import get_run_context, set_run_context
from timbal.tools import (
    SAPBAPI,
    SAPAccess,
    SAPBoundStatusUpdate,
    SAPHANARead,
    SAPHANAWrite,
    SAPMCPBinding,
    SAPMCPServer,
    SAPODataRead,
    SAPODataWrite,
)
from timbal.types.content import ToolUseContent
from timbal.types.message import Message


class Order(BaseModel):
    id: str


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    set_run_context(None)

    async def unexpected(*_args, **_kwargs):
        pytest.fail("A blocked operation must not invoke SAP")

    monkeypatch.setattr(SAPAccess, "invoke", unexpected)
    yield
    set_run_context(None)


def write():
    return SAPODataWrite(
        name="submit_order",
        access=SAPAccess(),
        object_name="Orders",
        endpoint="https://sap.example/private-endpoint",
        method="POST",
        input_model=Order,
        document_types=["order"],
        requires_approval=True,
    )


def audit():
    trace = get_run_context()._trace
    [span] = [s for s in trace.values() if s.metadata.get("sap")]
    [saved] = [s for s in trace._for_storage().values() if s.call_id == span.call_id]
    assert saved.input is None and saved.output is None
    assert saved.metadata["sap"] == span.metadata["sap"]
    assert "private-" not in str(span.model_dump())
    assert "private-" not in str(saved.model_dump())
    return saved.metadata


async def test_paused_and_rejected_write_record_selection_without_payload():
    tool = write()
    payload = {"id": "private-order"}
    paused = await tool(payload=payload).collect()
    assert paused.status.reason == "approval_required"
    expected = {"route": "published_api", "object": "Orders", "selected_by": "workflow", "document_types": ["order"]}
    assert audit()["sap"] == expected
    approval = audit()["approval"]["id"]
    await tool(
        payload=payload, parent_id=paused.run_id, resume={approval: {"approved": False, "reason": "private-note"}}
    ).collect()
    assert audit()["sap"] == expected
    assert audit()["approval"]["resolution"]["approved"] is False


async def test_paused_write_identifies_its_selecting_agent():
    tool = write()
    request = ToolUseContent(id="call", name=tool.name, input={"payload": {"id": "private-order"}})
    first = Message(role="assistant", content=[request], stop_reason="tool_use")
    agent = Agent(name="writer", model=TestModel(responses=[first]), tools=[tool], max_iter=2)
    result = await agent(prompt="submit").collect()
    assert result.status.reason == "approval_required"
    assert audit()["sap"] == {
        "selected_by": "agent",
        "agent": "writer",
        "route": "published_api",
        "object": "Orders",
        "document_types": ["order"],
    }


async def test_invalid_cds_read_still_has_an_audit_target():
    tool = SAPODataRead(
        access=SAPAccess(agent_selected=True),
        object_name="Z_Orders",
        cds=True,
        endpoint="https://sap.example/private-endpoint",
        properties=["ID"],
        order_by=["ID"],
    )
    result = await tool(limit="private-value").collect()
    assert result.status.code == "error"
    assert audit()["sap"] == {"selected_by": "agent", "route": "cds_view", "object": "Z_Orders"}


@pytest.mark.parametrize(
    "tool,params,route,obj,documents",
    [
        (
            SAPHANARead(
                access=SAPAccess(),
                integration="42",
                schema_name="REPORT",
                view='O"rders',
                columns=["ID"],
                order_by=["ID"],
                requires_approval=True,
            ),
            {"filters": {"ID": "private-key"}},
            "hana_view",
            '"REPORT"."O""rders"',
            None,
        ),
        (
            SAPHANAWrite(
                access=SAPAccess(),
                integration="42",
                object_name="Orders",
                statement="UPDATE private-table SET STATUS = ?",
                requires_approval=True,
            ),
            {"bindings": ["private-status"]},
            "hana_write",
            "Orders",
            [],
        ),
        (
            SAPBAPI(
                access=SAPAccess(),
                function="BAPI_ORDER",
                connect=lambda: None,
                read_only=False,
                input_model=Order,
                document_types=["order"],
                requires_approval=True,
            ),
            {"payload": {"id": "private-id"}},
            "published_api",
            "BAPI_ORDER",
            ["order"],
        ),
        (
            SAPBoundStatusUpdate(integration="42", operation="submit_status", requires_approval=True),
            {
                "event_id": "private-event",
                "entity_key": "private-id",
                "status": "private-status",
                "etag": 'W/"private-etag"',
            },
            "status_request",
            "submit_status",
            [],
        ),
    ],
)
async def test_configured_target_is_recorded_before_approval(tool, params, route, obj, documents):
    result = await tool(**params).collect()
    assert result.status.reason == "approval_required"
    expected = {"selected_by": "workflow", "route": route, "object": obj}
    if documents is not None:
        expected["document_types"] = documents
    assert audit()["sap"] == expected


def mcp_tool(*, read_only=False, approval="all"):
    server = SAPMCPServer(
        name="sap",
        kind="gateway",
        access=SAPAccess(),
        transport="http",
        url="https://sap.example/private-endpoint",
        headers={"Authorization": "Bearer private-token"},
        approval=approval,
        manifest={"orders": SAPMCPBinding(read_only=read_only, document_types=[] if read_only else ["order"])},
    )
    return server._make_tool(types.Tool(name="orders", inputSchema={"type": "object"}))


async def test_mcp_pause_and_rejection_keep_only_the_configured_selection():
    tool = mcp_tool()
    payload = {"id": "private-order", "route": "private-route", "object": "private-object"}
    paused = await tool(**payload).collect()
    assert paused.status.reason == "approval_required"
    expected = {"route": "sap_mcp_gateway", "object": "orders", "selected_by": "workflow", "document_types": ["order"]}
    assert audit()["sap"] == expected
    approval = audit()["approval"]["id"]
    await tool(
        **payload, parent_id=paused.run_id, resume={approval: {"approved": False, "reason": "private-note"}}
    ).collect()
    assert audit()["sap"] == expected
    assert audit()["approval"]["resolution"]["approved"] is False


async def test_mcp_paused_read_identifies_agent_without_document_types():
    tool = mcp_tool(read_only=True)
    request = ToolUseContent(id="call", name=tool.name, input={"id": "private-order"})
    first = Message(role="assistant", content=[request], stop_reason="tool_use")
    agent = Agent(name="reader", model=TestModel(responses=[first]), tools=[tool], max_iter=2)
    result = await agent(prompt="lookup").collect()
    assert result.status.reason == "approval_required"
    assert audit()["sap"] == {
        "selected_by": "agent",
        "agent": "reader",
        "route": "sap_mcp_gateway",
        "object": "orders",
    }


async def test_mcp_invalid_input_at_approval_still_records_selection():
    def validate_order(_tool, arguments):
        Order.model_validate(arguments)
        return True

    tool = mcp_tool(read_only=True, approval=validate_order)
    result = await tool(id={"invalid": "private-id"}).collect()
    assert result.status.reason == "approval_policy_error"
    assert audit()["sap"] == {"selected_by": "workflow", "route": "sap_mcp_gateway", "object": "orders"}


async def test_mcp_workflow_only_annotates_the_child_call():
    tool = mcp_tool(read_only=True)
    workflow = Workflow(name="lookup").step(tool)
    result = await workflow().collect()
    assert result.status.reason == "approval_required"
    assert audit()["sap"] == {"selected_by": "workflow", "route": "sap_mcp_gateway", "object": "orders"}
    assert "sap" not in get_run_context()._trace[result.call_id].metadata
