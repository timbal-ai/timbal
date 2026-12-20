"""Native BAPI transaction checks and HANA Cloud destination normalization."""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, ValidationError
from timbal.platform.integrations import Integration
from timbal.tools import SAPBAPI, SAPAccess, SAPHANARead


class _Input(BaseModel):
    id: str


def _bapi(connection):
    return SAPBAPI(
        access=SAPAccess(),
        function="BAPI_EXAMPLE",
        connect=lambda: connection,
        read_only=False,
        commit=True,
        document_types=["material"],
        input_model=_Input,
    )


@pytest.mark.parametrize("severity", ["E", "A", "X"])
@pytest.mark.parametrize("table", ["ET_RETURN", "ES_RETURN", "MESSAGES", "Z_MESSAGES_OUT"])
async def test_error_in_any_bapi_message_export_prevents_commit(table, severity):
    connection = MagicMock()
    message = {"TYPE": severity, "MESSAGE": "private text"}
    connection.call.return_value = {
        "RETURN": {"TYPE": "S"},
        table: message if table == "ES_RETURN" else [{"TYPE": "W"}, message],
    }
    with pytest.raises(RuntimeError, match="application error") as error:
        await _bapi(connection).handler(payload={"id": "1"})
    assert "private text" not in str(error.value)
    connection.call.assert_called_once_with("BAPI_EXAMPLE", id="1")
    connection.close.assert_called_once()


@pytest.mark.parametrize("messages", [None, "bad", [None], [{"TYPE": None}], [{"TYPE": "?"}], [{"MESSAGE": "bad"}]])
async def test_invalid_return_table_cannot_authorize_commit(messages):
    connection = MagicMock()
    connection.call.return_value = {"ET_RETURN": messages}
    with pytest.raises(RuntimeError, match="invalid message"):
        await _bapi(connection).handler(payload={"id": "1"})
    connection.call.assert_called_once_with("BAPI_EXAMPLE", id="1")
    connection.close.assert_called_once()


async def test_unrelated_business_type_does_not_count_as_a_bapi_message():
    connection = MagicMock()
    result = {"ITEMS": [{"TYPE": "E"}], "RETURN": {}, "ET_RETURN": [{"TYPE": "S"}]}
    connection.call.side_effect = [result, {"RETURN": {}}]
    assert await _bapi(connection).handler(payload={"id": "1"}) == result
    assert connection.call.call_count == 2


@pytest.mark.parametrize("row", [{"MSGTY": "X"}, {"TYPE": "A", "ID": "XX", "NUMBER": "001"}])
async def test_custom_message_table_cannot_authorize_commit(row):
    connection = MagicMock()
    connection.call.return_value = {"Z_LOG": [row]}
    with pytest.raises(RuntimeError, match="application error"):
        await _bapi(connection).handler(payload={"id": "1"})
    connection.call.assert_called_once_with("BAPI_EXAMPLE", id="1")


async def test_check_commit_response_too():
    connection = MagicMock()
    connection.call.side_effect = [
        {"ET_RETURN": [{"TYPE": "I"}, {"TYPE": "W"}]},
        {"ET_RETURN": [{"TYPE": "E"}]},
    ]
    with pytest.raises(RuntimeError, match="application error"):
        await _bapi(connection).handler(payload={"id": "1"})
    assert [call.args[0] for call in connection.call.call_args_list] == ["BAPI_EXAMPLE", "BAPI_TRANSACTION_COMMIT"]
    connection.close.assert_called_once()


@pytest.fixture
def hana(monkeypatch):
    connect = MagicMock()
    cursor = connect.return_value.cursor.return_value
    cursor.description = [("ID",)]
    cursor.fetchone.return_value = None
    monkeypatch.setitem(sys.modules, "hdbcli", SimpleNamespace(dbapi=SimpleNamespace(connect=connect)))
    return connect


def _reader(**kwargs):
    return SAPHANARead(access=SAPAccess(), schema_name="R", view="V", columns=["ID"], order_by=["ID"], **kwargs)


def _connection(**creds):
    integration = MagicMock(spec=Integration)
    integration.resolve = AsyncMock(return_value={"user": "reader", "password": "private", **creds})
    return integration


@pytest.mark.parametrize("pin", ["HANA.example", "hana.example:443", "https://HANA.example:443/"])
async def test_hana_normalizes_both_sides_of_host_pin(pin, hana):
    await _reader(host=pin, integration=_connection(host="https://HANA.example:443")).handler()
    assert hana.call_args.kwargs["address"] == "hana.example"
    assert hana.call_args.kwargs["port"] == 443


async def test_hana_normalizes_a_direct_host_before_calling_driver(hana):
    await _reader(host="https://HANA.example:443/", user="reader", password="private").handler()
    assert hana.call_args.kwargs["address"] == "hana.example"


@pytest.mark.parametrize("host", ["hana.example:30015", "https://hana.example/other", "*.example"])
def test_hana_refuses_ambiguous_pin(host):
    with pytest.raises(ValidationError):
        _reader(host=host, integration=_connection(host="hana.example"))


@pytest.mark.parametrize("creds", [{"host": "hana.example:30015"}, {"host": "hana.example", "port": 30015}])
async def test_hana_does_not_ignore_a_different_bound_port(creds, hana):
    with pytest.raises(ValueError, match="443"):
        await _reader(host="https://hana.example", integration=_connection(**creds)).handler()
    hana.assert_not_called()
