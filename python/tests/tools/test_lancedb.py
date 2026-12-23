"""Which database the LanceDB tools open. Cloud calls use a stand-in, local calls use a temporary directory."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("lancedb")

from timbal.core.tool import Tool
from timbal.platform.integrations import Integration
from timbal.tools import lancedb as tools

TOOLS = [cls for _, cls in sorted(vars(tools).items()) if inspect.isclass(cls) and cls.__module__ == tools.__name__]
every_tool = pytest.mark.parametrize("cls", TOOLS, ids=lambda cls: cls.__name__)


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """(database, key) of every connection made."""
    calls: list[tuple[str, str]] = []

    def connect(uri: str, api_key: str) -> MagicMock:
        calls.append((uri, api_key))
        return MagicMock()

    monkeypatch.setattr(tools.lancedb, "connect", connect)
    monkeypatch.setenv("LANCEDB_API_KEY", "env-key")
    return calls


def connection(monkeypatch: pytest.MonkeyPatch, **holds: str | None) -> Integration:
    async def resolve(_self: Integration) -> dict[str, str | None]:
        return holds

    monkeypatch.setattr(Integration, "resolve", resolve)
    return Integration("lancedb", "1")


async def call(tool: Tool, db_uri: str | None = None) -> Any:
    some = {"table_name": "t", "column_name": "c", "schema": {"id": "string"}, "data": [{"id": "1"}], "vector": [0.1]}
    some |= {"query": "q", "where": "id = '1'"}
    fields = tool.params_model.model_fields
    params = tool.params_model.model_validate(
        {name: value for name, value in some.items() if name in fields and fields[name].is_required()}
        | {"db_uri": db_uri}
    )
    return await tool.handler(**{name: getattr(params, name) for name in fields})


def test_every_tool_takes_a_database() -> None:
    assert len(TOOLS) == 11
    assert all("db_uri" in cls().params_model.model_fields for cls in TOOLS)


@every_tool
async def test_only_a_cloud_database(cls: type[Tool], opened: list[tuple[str, str]]) -> None:
    wrong = [
        "https://evil.test",
        "http://default-p73jfr",
        "db://evil.test\\",
        "db://evil.test/x",
        "db://evil.test?x",
        "db://evil.test#",
        "db://default-p73jfr@evil.test",
        "db://evil.test:443",
        "db://",
        "s3://bucket/x",
        "/etc",
    ]
    for db_uri in wrong:
        with pytest.raises(ValueError, match="Nothing was sent"):
            await call(cls(), db_uri)
        assert opened == [], db_uri
    await call(cls(), "db://default-p73jfr")
    assert opened == [("db://default-p73jfr", "env-key")]


@every_tool
async def test_only_the_connections_own(
    cls: type[Tool], opened: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = cls(integration=connection(monkeypatch, api_key="connection-key", db_uri="db://ours"))
    for db_uri in ("db://theirs", "db://ours.evil.test", "https://ours"):
        with pytest.raises(ValueError, match="Nothing was sent"):
            await call(tool, db_uri)
        assert opened == [], db_uri
    await call(tool)
    await call(tool, "db://ours/")
    assert opened == [("db://ours", "connection-key")] * 2


async def test_a_connection_without_a_database(opened: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch) -> None:
    tool = tools.LanceDBListTables(integration=connection(monkeypatch, api_key="connection-key"))
    await call(tool, "db://named")
    assert opened == [("db://named", "connection-key")]
    with pytest.raises(ValueError, match="db_uri not provided"):
        await call(tool)


@pytest.mark.parametrize("credentials", [{}, {"api_key": None}, {"api_key": ""}])
async def test_connection_can_open_its_local_database_without_a_cloud_key(
    credentials: dict[str, str | None], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LANCEDB_API_KEY", raising=False)
    tool = tools.LanceDBListTables(integration=connection(monkeypatch, db_uri=str(tmp_path), **credentials))
    assert await call(tool) == {"tables": [], "count": 0}
    with pytest.raises(ValueError, match="connection's own"):
        await call(tool, str(tmp_path / "other"))


@pytest.mark.parametrize("configured", [True, False])
async def test_cloud_database_still_requires_the_connections_key(
    configured: bool, opened: list[tuple[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = "db://ours"
    tool = tools.LanceDBListTables(integration=connection(monkeypatch, db_uri=uri if configured else None))
    with pytest.raises(ValueError, match="LanceDB API key not found"):
        await call(tool, None if configured else uri)
    assert opened == []
