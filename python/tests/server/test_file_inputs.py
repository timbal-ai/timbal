"""HTTP attachment policy and separation from local Python and custom sidecars."""

import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from timbal import Tool
from timbal.server.http import create_app
from timbal.server.jobs import JobStore
from timbal.types.content import FileContent
from timbal.types.file import File
from timbal.types.message import Message
from timbal.utils import ImportSpec


@pytest.fixture
def app(monkeypatch):
    fixture = Path(__file__).parent / "fixtures" / "tool_fixture.py"
    monkeypatch.setenv("TIMBAL_RUNNABLE", f"{fixture}::tool_fixture")
    app = create_app()
    app.state.job_store = JobStore()
    return app


@pytest.mark.parametrize("route", ["/run", "/stream"])
@pytest.mark.parametrize(
    "source",
    [
        "report.txt",
        "../report.txt",
        "~/report.txt",
        "/report.txt",
        r"C:\report.txt",
        r"\\share\report.txt",
        "file:///report.txt",
        "https://[report.txt",
        {"path": "report.txt"},
    ],
)
def test_nested_file_blocks_are_rejected_before_jobs(app, route, source):
    app.state.runnable = Mock()
    app.state.job_store.create_job = Mock(side_effect=AssertionError("unexpected job"))
    block = {"type": "file", "file": source, "name": "report"}
    body = {"messages": [{"role": "user", "content": [{"type": "tool_result", "content": [block]}]}]}
    response = TestClient(app).post(route, json=body)
    assert response.status_code == 422
    assert "report.txt" not in response.text
    app.state.job_store.create_job.assert_not_called()


class Bundle(BaseModel):
    documents: list[File]


@pytest.mark.parametrize("route", ["/run", "/stream"])
def test_typed_input_is_protected_inside_background_job(app, tmp_path, route):
    path = tmp_path / "report.txt"
    path.write_text("synthetic fixture")
    received = []

    def inspect_bundle(bundle: Bundle) -> str:
        received.append(bundle)
        return "accepted"

    app.state.runnable = Tool(handler=inspect_bundle)
    response = TestClient(app).post(route, json={"bundle": {"documents": [str(path)]}})
    assert "Invalid attachment source" in response.text
    assert "synthetic fixture" not in response.text
    assert not received


def test_http_uploads_and_explicit_application_files_still_work(app, tmp_path):
    path = tmp_path / "reference.txt"
    path.write_bytes(b"server")

    def summarize(prompt: Message, reference: str) -> str:
        assert reference == str(path)
        # A server-owned resource, independent of the text supplied by a caller.
        resource = FileContent(file=File(path))
        return (resource.file.read() + prompt.content[0].file.read()).decode()

    app.state.runnable = Tool(handler=summarize)
    block = {"type": "file", "file": "data:text/plain;base64,aGVsbG8=", "name": "document.txt"}
    response = TestClient(app).post("/run", json={"prompt": [block], "reference": str(path)})
    assert "serverhello" in response.text


async def test_custom_sidecar_can_stage_local_files_while_http_is_active(app, tmp_path):
    import httpx

    path = tmp_path / "staged.txt"
    path.write_bytes(b"staged")
    block = {"type": "file", "file": str(path)}
    active = asyncio.Event()
    release = asyncio.Event()

    async def inspect_inputs(text: str) -> str:
        active.set()
        await release.wait()
        with pytest.raises(ValueError, match="Invalid attachment source"):
            Message.validate({"role": "user", "content": [block]}, from_history=True)
        with pytest.raises(ValueError, match="Invalid attachment source"):
            FileContent(file=text)
        return "checked"

    app.state.runnable = Tool(handler=inspect_inputs)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        task = asyncio.create_task(client.post("/run", json={"text": str(path)}))
        try:
            await asyncio.wait_for(active.wait(), timeout=5)
            # Composer uses these same conversions in its own FastAPI app.
            assert Message.validate(block).content[0].file.read() == b"staged"
            assert File.validate(path).read() == b"staged"
        finally:
            release.set()
        assert (await task).json()["output"] == "checked"


def test_web_references_are_still_accepted_without_fetching(app, monkeypatch):
    def describe(document: File) -> str:
        return document.__source_scheme__

    app.state.runnable = Tool(handler=describe)
    monkeypatch.setattr(File, "_fetch_http_file", Mock(side_effect=AssertionError("unexpected fetch")))
    response = TestClient(app).post("/run", json={"document": "https://example.invalid/report.txt"})
    assert response.json()["output"] == "url"
    File._fetch_http_file.assert_not_called()


def test_startup_can_load_assets_but_recovered_chat_tasks_reject_paths(app, tmp_path, monkeypatch):
    path = tmp_path / "asset.txt"
    path.write_bytes(b"asset")
    load = ImportSpec.load
    phases = []

    def load_asset(spec):
        assert File.validate(path).read() == b"asset"
        phases.append("loaded")
        return load(spec)

    async def restore(_app):
        async def replay():
            with pytest.raises(ValueError, match="Invalid attachment source"):
                File.validate(str(path), from_history=True)
            phases.append("replayed")

        await asyncio.create_task(replay())

    monkeypatch.setattr(ImportSpec, "load", load_asset)
    monkeypatch.setattr("timbal.server.chat.restore_chat_sessions", restore)
    with TestClient(app):
        assert phases == ["loaded", "replayed"]
