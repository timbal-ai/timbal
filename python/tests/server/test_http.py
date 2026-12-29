import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from timbal import __version__
from timbal.server.http import create_app
from timbal.server.jobs import JobStore, RunIdInUse
from timbal.utils import ImportSpec


def _stream_client(app) -> httpx.AsyncClient:
    # Exercise the decoder from timbal[zstd]. Starlette's TestClient may use
    # httpx2, whose optional zstd decoder is a separate dependency.
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


class TestHttpScript:
    @pytest.fixture
    def tool_fixture_file(self):
        return Path(__file__).parent / "fixtures" / "tool_fixture.py"

    @pytest.fixture
    def agent_fixture_file(self):
        return Path(__file__).parent / "fixtures" / "agent_fixture.py"

    def test_version_flag(self):
        """Test the --version flag outputs correct version."""
        result = subprocess.run(
            [sys.executable, "-m", "timbal.server.http", "--version"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent.parent,
        )

        assert result.returncode == 0
        assert f"timbal.server.http {__version__}" in result.stdout

    def test_no_import_spec_error(self):
        """Test error when no import spec is provided."""
        env = os.environ.copy()
        env.pop("TIMBAL_RUNNABLE", None)
        env.pop("TIMBAL_FLOW", None)
        result = subprocess.run(
            [sys.executable, "-m", "timbal.server.http"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent.parent,
            env=env,
        )

        assert result.returncode == 1
        assert "No import spec provided" in result.stderr

    def test_invalid_import_spec_format(self):
        """Test error with invalid import spec format."""
        result = subprocess.run(
            [sys.executable, "-m", "timbal.server.http", "--import_spec", "invalid_format"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent.parent,
        )

        assert result.returncode == 1
        assert "Invalid import spec format" in result.stderr

    def test_empty_import_spec_parts(self):
        """Test error with malformed import spec (missing ::)."""
        result = subprocess.run(
            [sys.executable, "-m", "timbal.server.http", "--import_spec", "just_a_path"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent.parent,
        )

        assert result.returncode == 1
        assert "Invalid import spec format" in result.stderr

    def test_too_many_import_spec_parts(self):
        """Test error with malformed import spec (too many :: parts)."""
        result = subprocess.run(
            [sys.executable, "-m", "timbal.server.http", "--import_spec", "path::target::extra"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent.parent,
        )

        assert result.returncode == 1
        assert "Invalid import spec format" in result.stderr


class TestFastAPIApp:
    @pytest.fixture
    def tool_fixture_file(self):
        return Path(__file__).parent / "fixtures" / "tool_fixture.py"

    @pytest.fixture
    def agent_fixture_file(self):
        return Path(__file__).parent / "fixtures" / "agent_fixture.py"

    @pytest.fixture
    def tool_import_spec(self, tool_fixture_file):
        """Create a real ImportSpec for the tool fixture."""
        return ImportSpec(path=tool_fixture_file, target="tool_fixture")

    @pytest.fixture
    def agent_import_spec(self, agent_fixture_file):
        """Create a real ImportSpec for the agent fixture."""
        return ImportSpec(path=agent_fixture_file, target="agent_fixture")

    @pytest.fixture
    def tool_app(self, tool_import_spec, monkeypatch):
        """Create a FastAPI app with real tool fixture."""
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tool_import_spec.path}::{tool_import_spec.target}")
        app = create_app()
        # Manually load the runnable since TestClient doesn't trigger lifespan
        app.state.runnable = tool_import_spec.load()
        app.state.job_store = JobStore()
        return app

    @pytest.fixture
    def agent_app(self, agent_import_spec, monkeypatch):
        """Create a FastAPI app with real agent fixture."""
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{agent_import_spec.path}::{agent_import_spec.target}")
        app = create_app()
        # Manually load the runnable since TestClient doesn't trigger lifespan
        app.state.runnable = agent_import_spec.load()
        app.state.job_store = JobStore()
        return app

    @pytest.fixture
    def tool_client(self, tool_app):
        """Create a test client with tool fixture."""
        return TestClient(tool_app)

    @pytest.fixture
    def agent_client(self, agent_app):
        """Create a test client with agent fixture."""
        return TestClient(agent_app)

    def test_healthcheck_endpoint(self, tool_client):
        """Test /healthcheck endpoint returns 204."""
        response = tool_client.get("/healthcheck")
        assert response.status_code == 204

    def test_voice_config_endpoint_reports_the_agents_declaration(self, agent_app, agent_client):
        """``GET /voice_config`` hands a remote media host the agent's own
        ``voice_config`` — sparse, JSON-safe, server-only keys withheld."""
        # Nothing declared → empty block, still 200 (the caller merges over it).
        r = agent_client.get("/voice_config")
        assert r.status_code == 200
        assert r.json() == {"voice_config": {}}

        agent_app.state.runnable.voice_config = {
            "language": "es",
            "greeting": {"text": "Hola, ¿en qué te ayudo?", "interruptible": False},
            "recording": {"dir": "/var/lib/rec"},
        }
        r = agent_client.get("/voice_config")
        assert r.status_code == 200
        assert r.json() == {
            "voice_config": {
                "language": "es",
                "greeting": {"text": "Hola, ¿en qué te ayudo?", "interruptible": False},
            }
        }

    def test_params_model_schema_endpoint_tool(self, tool_client):
        """Test /params_model_schema endpoint returns correct schema for tool."""
        response = tool_client.get("/params_model_schema")
        assert response.status_code == 200

        data = response.json()
        assert "properties" in data
        assert "x" in data["properties"]
        assert data["properties"]["x"]["type"] == "string"

    def test_params_model_schema_endpoint_agent(self, agent_client):
        """Test /params_model_schema endpoint returns correct schema for agent."""
        response = agent_client.get("/params_model_schema")
        assert response.status_code == 200

        data = response.json()
        assert "properties" in data

    def test_return_model_schema_endpoint_tool(self, tool_client):
        """Test /return_model_schema endpoint returns correct schema for tool."""
        response = tool_client.get("/return_model_schema")
        assert response.status_code == 200

        data = response.json()
        assert isinstance(data, dict)

    def test_return_model_schema_endpoint_agent(self, agent_client):
        """Test /return_model_schema endpoint returns correct schema for agent."""
        response = agent_client.get("/return_model_schema")
        assert response.status_code == 200

        data = response.json()
        assert isinstance(data, dict)

    def test_run_endpoint_tool_without_context(self, tool_client):
        """Test /run endpoint with tool fixture without run context."""
        test_data = {"x": "test input"}

        response = tool_client.post("/run", json=test_data)
        assert response.status_code == 200

        data = response.json()
        assert "result: test input" in str(data)

    def test_run_endpoint_tool_with_context(self, tool_client):
        """Test /run endpoint with tool fixture with run context."""
        run_context = {"trace_id": "test-trace-id", "span_id": "test-span-id"}
        test_data = {"x": "test input", "context": run_context}

        response = tool_client.post("/run", json=test_data)
        assert response.status_code == 200

        data = response.json()
        assert "result: test input" in str(data)

    def test_run_endpoint_tool_with_legacy_run_context(self, tool_client):
        """Test /run endpoint with tool fixture with legacy run_context key."""
        run_context = {"trace_id": "test-trace-id", "span_id": "test-span-id"}
        test_data = {"x": "test input", "run_context": run_context}

        response = tool_client.post("/run", json=test_data)
        assert response.status_code == 200

        data = response.json()
        assert "result: test input" in str(data)

    def test_stream_endpoint_tool(self, tool_client):
        """Test /stream endpoint with tool fixture."""
        test_data = {"x": "test input"}

        response = tool_client.post("/stream", json=test_data)
        # Stream endpoint should return 200 with event-stream content type
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

    def test_cancel_endpoint_nonexistent_job(self, tool_client):
        """Test /cancel endpoint returns 404 for non-existent job."""
        response = tool_client.post("/cancel/nonexistent-job-id")
        assert response.status_code == 404
        assert response.json() == {"error": "Job not found or already completed"}

    def test_run_endpoint_uses_run_id_from_context(self, tool_app):
        """Test that /run endpoint uses run_id from context as job_id."""
        client = TestClient(tool_app)
        run_id = "custom-run-id-123"
        test_data = {
            "x": "test input",
            "context": {"run_id": run_id},
        }

        # The job will complete immediately for tool fixture,
        # but we can verify the job was created with the correct ID
        # by checking cancel returns 404 after completion
        response = client.post("/run", json=test_data)
        assert response.status_code == 200

        # A finished job is still addressable (it is retained so a late reader
        # can replay it), but it is no longer cancellable.
        cancel_response = client.post(f"/cancel/{run_id}")
        assert cancel_response.status_code == 404

    def test_stream_endpoint_uses_run_id_from_context(self, tool_app):
        """Test that /stream endpoint uses run_id from context as job_id."""
        client = TestClient(tool_app)
        run_id = "custom-stream-run-id-456"
        test_data = {
            "x": "test input",
            "context": {"run_id": run_id},
        }

        response = client.post("/stream", json=test_data)
        assert response.status_code == 200

        # A finished job is still addressable (it is retained so a late reader
        # can replay it), but it is no longer cancellable.
        cancel_response = client.post(f"/cancel/{run_id}")
        assert cancel_response.status_code == 404


class TestRunEventsEndpoint:
    """`GET /runs/{run_id}/events` — the reconnect path for a dropped stream."""

    @pytest.fixture
    def tool_fixture_file(self):
        return Path(__file__).parent / "fixtures" / "tool_fixture.py"

    @pytest.fixture
    def tool_app(self, tool_fixture_file, monkeypatch):
        import_spec = ImportSpec(path=tool_fixture_file, target="tool_fixture")
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{import_spec.path}::{import_spec.target}")
        app = create_app()
        app.state.runnable = import_spec.load()
        app.state.job_store = JobStore()
        return app

    @pytest.fixture
    def client(self, tool_app):
        return TestClient(tool_app)

    def test_a_finished_run_replays_from_the_start(self, client):
        run_id = "replay-me"
        client.post("/stream", json={"x": "test input", "context": {"id": run_id}})

        body = client.get(f"/runs/{run_id}/events").json()

        assert body["run_id"] == run_id
        assert body["expired"] is False
        assert body["done"] is True
        assert [event["seq"] for event in body["events"]] == list(
            range(1, len(body["events"]) + 1)
        )
        assert body["next_cursor"] == body["events"][-1]["seq"]

    def test_sse_and_replay_share_one_snapshot_per_yield(self, tool_app, client):
        # A producer may reuse a mutable object, even across yields in the
        # same loop turn. Each sequence number must keep its own payload.
        calls = []

        class Event:
            def model_dump(self, mode):
                calls.append(mode)
                return {"text": self.text}

        async def stream(**_kwargs):
            event = Event()
            for text in ("héllo", "🌍"):
                event.text = text
                yield event
            event.text = "changed"

        tool_app.state.runnable = stream
        response = client.post("/stream", json={"context": {"id": "snapshot"}})
        expected = [{"text": "héllo"}, {"text": "🌍"}]
        assert response.text == "".join(
            f"id: {seq}\ndata: {json.dumps(data)}\n\n" for seq, data in enumerate(expected, 1)
        )
        events = client.get("/runs/snapshot/events").json()["events"]
        assert events == [{"seq": seq, "data": data} for seq, data in enumerate(expected, 1)]
        assert calls == ["json", "json"]

    def test_bad_snapshot_marks_a_gap_and_does_not_abort_the_run(self, tool_app, client):
        finished = []

        class BadEvent:
            def model_dump(self, mode):
                assert mode == "json"
                return {"unexpected": object()}

        async def stream(**_kwargs):
            yield _Tick(n=1)
            yield BadEvent()
            finished.append(True)
            yield _Tick(n=3)

        tool_app.state.runnable = stream
        response = client.post("/stream", json={"context": {"id": "bad-event"}})
        assert finished == [True]
        assert "event: expired" in response.text
        assert client.get("/runs/bad-event/events?after=1").json()["expired"]
        tail = client.get("/runs/bad-event/events?after=2").json()
        assert tail["done"] and not tail["expired"]
        assert tail["events"] == [{"seq": 3, "data": {"n": 3}}]

    @pytest.mark.parametrize("include_inputs", [True, False])
    def test_output_inputs_are_a_per_reader_choice(self, tool_app, client, include_inputs):
        class Event(BaseModel):
            type: str
            input: dict
            output: dict

        delta = {"type": "DELTA", "input": {"keep": True}, "output": {}}
        output = {"type": "OUTPUT", "input": {"messages": ["🌍"]}, "output": {"input": "nested"}}

        async def stream(**_kwargs):
            yield Event(**delta)
            yield Event(**output)

        tool_app.state.runnable = stream
        url = "/stream" if include_inputs else "/stream?include_inputs=false"
        response = client.post(url, json={"context": {"id": "views"}})
        compact = {"type": "OUTPUT", "output": {"input": "nested"}}
        assert response.text == (
            f"id: 1\ndata: {json.dumps(delta)}\n\nid: 2\ndata: {json.dumps(output if include_inputs else compact)}\n\n"
        )
        replay = "/runs/views/events"
        tail = client.get(replay, params={"after": 1, "limit": 1, "include_inputs": False}).json()
        assert tail["events"] == [{"seq": 2, "data": compact}]
        assert tail["next_cursor"] == 2 and tail["done"] and not tail["expired"]
        assert client.get(replay).json()["events"] == [{"seq": 1, "data": delta}, {"seq": 2, "data": output}]

    def test_omitting_inputs_does_not_change_the_replay_budget(self, tool_app, client):
        class Event(BaseModel):
            type: str = "OUTPUT"
            input: str = "x" * 2048

        async def stream(**_kwargs):
            yield Event()
            yield Event()

        tool_app.state.runnable = stream
        tool_app.state.job_store = JobStore(max_bytes=1024)
        client.post("/stream?include_inputs=false", json={"context": {"id": "oversized"}})
        replay = "/runs/oversized/events"
        assert client.get(replay, params={"include_inputs": False}).json()["expired"]
        assert client.get(replay, params={"after": 1}).json()["events"] == [{"seq": 2, "data": Event().model_dump()}]

    @pytest.mark.parametrize("url", ["/stream", "/stream?include_inputs=false", "/stream?compress=false"])
    def test_stream_compression_is_opt_in(self, client, url):
        response = client.post(url, json={"x": "hello"}, headers={"Accept-Encoding": "zstd"})
        assert response.status_code == 200 and "content-encoding" not in response.headers
        assert "id: 1\ndata: " in response.text

    @pytest.mark.parametrize("encoding", ["*", "gzip, zstd;q=0", "zstd;q=0.1, identity", "zstd;q=bad", "x-zstd"])
    def test_compression_requires_explicit_support(self, client, encoding):
        response = client.post("/stream?compress=true", json={"x": "hello"}, headers={"Accept-Encoding": encoding})
        assert response.status_code == 200 and "content-encoding" not in response.headers
        assert "Accept-Encoding" in response.headers["vary"]

    def test_no_optional_encoder_still_streams(self, client, monkeypatch):
        monkeypatch.setitem(sys.modules, "zstandard", None)
        response = client.post("/stream?compress=true", json={"x": "hello"}, headers={"Accept-Encoding": "zstd"})
        assert "content-encoding" not in response.headers
        assert "id: 1\ndata: " in response.text

    @pytest.mark.parametrize("include_inputs", [True, False])
    async def test_zstd_matches_full_replay(self, tool_app, include_inputs):
        pytest.importorskip("zstandard")
        async with _stream_client(tool_app) as client:
            response = await client.post(
                "/stream",
                params={"compress": True, "include_inputs": include_inputs},
                json={"x": "hello", "context": {"id": "encoded", "tool_policy": "read_only"}},
                headers={"Accept-Encoding": "gzip, ZsTd; q=0.8"},
            )
            replay = await client.get("/runs/encoded/events")
        assert response.headers["content-encoding"] == "zstd"
        assert response.headers["x-timbal-tool-policy"] == "read_only"
        assert "Accept-Encoding" in response.headers["vary"]
        events = replay.json()["events"]
        outputs = [e["data"] for e in events if e["data"]["type"] == "OUTPUT"]
        assert outputs and outputs[-1]["input"]["x"] == "hello"
        if not include_inputs:
            for output in outputs:
                del output["input"]
        assert events and response.text == "".join(
            f"id: {event['seq']}\ndata: {json.dumps(event['data'])}\n\n" for event in events
        )

    def test_replay_byte_limit_counts_the_sse_payload(self, tool_app, client):
        payload_size = len(json.dumps({"n": 0}).encode())
        tool_app.state.runnable = _burst
        tool_app.state.job_store = JobStore(max_bytes=2 * payload_size)
        client.post("/stream", json={"context": {"id": "byte-limit"}})
        assert client.get("/runs/byte-limit/events?after=2").json()["expired"]
        events = client.get("/runs/byte-limit/events?after=3").json()["events"]
        assert events == [{"seq": 4, "data": {"n": 3}}, {"seq": 5, "data": {"n": 4}}]

    def test_a_cursor_returns_only_what_came_after_it(self, client):
        run_id = "resume-me"
        client.post("/stream", json={"x": "test input", "context": {"id": run_id}})

        everything = client.get(f"/runs/{run_id}/events").json()["events"]
        tail = client.get(f"/runs/{run_id}/events", params={"after": 1}).json()["events"]

        assert [event["seq"] for event in tail] == [
            event["seq"] for event in everything if event["seq"] > 1
        ]

    def test_paging_stops_short_of_done(self, client):
        run_id = "page-me"
        client.post("/stream", json={"x": "test input", "context": {"id": run_id}})

        first = client.get(f"/runs/{run_id}/events", params={"limit": 1}).json()

        assert len(first["events"]) == 1
        assert first["next_cursor"] == 1
        # More events are buffered, so the run being over must not read as done.
        assert first["done"] is False

        rest = client.get(
            f"/runs/{run_id}/events", params={"after": first["next_cursor"]}
        ).json()

        assert rest["done"] is True

    def test_an_unknown_run_is_expired_not_a_clean_ending(self, client):
        """The whole point of the flag: this must not look like a drained stream."""
        body = client.get("/runs/never-existed/events", params={"after": 7}).json()

        assert body["expired"] is True
        assert body["done"] is True
        assert body["events"] == []
        assert body["next_cursor"] == 7

    def test_a_reaped_run_is_expired_too(self, tool_app):
        tool_app.state.job_store = JobStore(retention_secs=0)
        client = TestClient(tool_app)
        run_id = "reap-me"
        client.post("/stream", json={"x": "test input", "context": {"id": run_id}})

        tool_app.state.job_store.reap()

        assert client.get(f"/runs/{run_id}/events").json()["expired"] is True

    def test_waiting_on_a_finished_run_returns_immediately(self, client):
        run_id = "no-wait"
        client.post("/stream", json={"x": "test input", "context": {"id": run_id}})

        body = client.get(
            f"/runs/{run_id}/events",
            params={"after": 9999, "wait_ms": 30000},
        ).json()

        assert body["done"] is True
        assert body["events"] == []

    def test_a_run_keeps_no_log_to_replay(self, client):
        """`/run` has one reader and no reconnect, so it holds nothing to replay."""
        run_id = "not-streamed"
        client.post("/run", json={"x": "test input", "context": {"id": run_id}})

        body = client.get(f"/runs/{run_id}/events").json()

        assert body["expired"] is True
        assert body["done"] is True
        assert body["events"] == []

    def test_a_run_id_already_in_use_is_a_conflict(self, tool_app, client, monkeypatch):
        """Silently orphaning the run that already owns the id is the alternative."""

        def already_taken(*_args, **_kwargs):
            raise RunIdInUse("dup")

        monkeypatch.setattr(tool_app.state.job_store, "create_job", already_taken)

        response = client.post("/stream", json={"x": "test input", "context": {"id": "dup"}})

        assert response.status_code == 409
        assert "dup" in response.json()["detail"]

    def test_a_cursor_behind_the_floor_is_expired(self, tool_app):
        """Trimming the head must not look like replay-from-zero succeeded."""
        tool_app.state.job_store = JobStore(max_events=1)
        client = TestClient(tool_app)
        run_id = "trimmed"
        client.post("/stream", json={"x": "test input", "context": {"id": run_id}})

        from_zero = client.get(f"/runs/{run_id}/events").json()
        assert from_zero["expired"] is True
        assert from_zero["events"] == []
        assert from_zero["next_cursor"] == 0

        job = tool_app.state.job_store.get_job(run_id)
        assert job is not None
        tail = client.get(
            f"/runs/{run_id}/events", params={"after": job.forgotten_through}
        ).json()
        assert tail["expired"] is False
        assert tail["events"]
        assert tail["done"] is True


class _Tick(BaseModel):
    n: int


async def _burst(**_kwargs):
    """Emits its whole run before a reader is ever scheduled.

    No awaits between yields, so the producer task drains to completion in one
    slice of the event loop — which is how a reader deterministically ends up
    behind a small ring's floor.
    """
    for n in range(5):
        yield _Tick(n=n)


class TestTruncationIsAnnounced:
    """A reader the log outran must not be told the run ended cleanly."""

    @pytest.fixture
    def burst_app(self, monkeypatch):
        monkeypatch.setenv("TIMBAL_RUNNABLE", "unused.py::unused")
        app = create_app()
        app.state.runnable = _burst
        # One event of headroom: whatever the reader has not taken by the time
        # the next event lands is gone.
        app.state.job_store = JobStore(max_events=1)
        return app

    @pytest.mark.parametrize("compress", [False, True])
    async def test_a_stream_the_log_outran_says_so(self, burst_app, compress):
        if compress:
            pytest.importorskip("zstandard")
        async with _stream_client(burst_app) as client:
            response = await client.post(
                "/stream",
                params={"compress": compress},
                headers={"Accept-Encoding": "zstd"},
                json={"context": {"id": "outrun-stream"}},
            )
        assert response.headers.get("content-encoding") == ("zstd" if compress else None)
        assert "event: expired" in response.text
        assert '"expired": true' in response.text

    def test_a_run_the_log_outran_fails_instead_of_lying(self, burst_app):
        """Returning the last event it happened to see would report a mid-run
        event as the run's output."""
        client = TestClient(burst_app)

        response = client.post("/run", json={"context": {"id": "outrun-run"}})

        assert response.status_code == 500
        assert "trimmed" in response.json()["detail"]

    def test_an_uncut_stream_carries_no_expired_frame(self, monkeypatch):
        monkeypatch.setenv("TIMBAL_RUNNABLE", "unused.py::unused")
        app = create_app()
        app.state.runnable = _burst
        app.state.job_store = JobStore()
        client = TestClient(app)

        body = client.post("/stream", json={"context": {"id": "intact"}}).text

        assert "event: expired" not in body
        assert body.count("data: ") == 5


class TestServerLifecycle:
    @pytest.fixture
    def tool_fixture_file(self):
        return Path(__file__).parent / "fixtures" / "tool_fixture.py"

    @pytest.fixture
    def tool_import_spec(self, tool_fixture_file):
        """Create a real ImportSpec for the tool fixture."""
        return ImportSpec(path=tool_fixture_file, target="tool_fixture")

    def test_create_app_basic(self, tool_import_spec, monkeypatch):
        """Test basic FastAPI app creation with real import spec."""
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{tool_import_spec.path}::{tool_import_spec.target}")
        app = create_app()

        # Verify app was created successfully
        assert app is not None
        assert hasattr(app, "state")

    def test_import_spec_loading(self, tool_import_spec):
        """Test that ImportSpec can load the real runnable."""
        runnable = tool_import_spec.load()

        # Verify the loaded runnable has expected attributes
        assert hasattr(runnable, "params_model_schema")
        assert hasattr(runnable, "return_model_schema")
        assert callable(runnable)

    def test_create_app_raises_without_env_var(self, monkeypatch):
        """Cover line 47: RuntimeError when TIMBAL_RUNNABLE is not set."""
        monkeypatch.delenv("TIMBAL_RUNNABLE", raising=False)
        with pytest.raises(RuntimeError, match="TIMBAL_RUNNABLE"):
            create_app()

    def test_ngrok_env_var_detection(self):
        """Test ngrok integration environment variable detection."""
        # Test that env var detection works correctly
        original_value = os.environ.get("TIMBAL_ENABLE_NGROK")

        try:
            os.environ["TIMBAL_ENABLE_NGROK"] = "true"
            assert os.getenv("TIMBAL_ENABLE_NGROK", "false").lower() == "true"

            os.environ["TIMBAL_ENABLE_NGROK"] = "false"
            assert os.getenv("TIMBAL_ENABLE_NGROK", "false").lower() == "false"
        finally:
            if original_value is not None:
                os.environ["TIMBAL_ENABLE_NGROK"] = original_value
            elif "TIMBAL_ENABLE_NGROK" in os.environ:
                del os.environ["TIMBAL_ENABLE_NGROK"]



class TestContextTrigger:
    """``context.trigger`` on ``/run`` and ``/stream``: an object is stamped on the run's root, and so reaches the
    output. What a JSON response cannot carry (NaN, Infinity, a lone surrogate) is a 400 before any job starts,
    not a 500 once the tools have acted (a retry would act again)."""

    @pytest.fixture
    def app(self, monkeypatch):
        import_spec = ImportSpec(
            path=Path(__file__).parent / "fixtures" / "policy_agent_fixture.py", target="policy_agent"
        )
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{import_spec.path}::{import_spec.target}")
        app = create_app()
        app.state.runnable = import_spec.load()
        app.state.job_store = JobStore()
        fixture().WRITES.clear()
        fixture().DONE.clear()
        return app

    @staticmethod
    def _post(app, route, body):
        return TestClient(app).post(route, content=body, headers={"content-type": "application/json"})

    @pytest.mark.parametrize("route", ["/run", "/stream"])
    @pytest.mark.parametrize(
        "trigger",
        ['{"kind": "routine", "ratio": NaN}', '{"kind": "routine", "at": [Infinity]}', '{"note": "\\ud800"}'],
        ids=["nan", "infinity", "surrogate"],
    )
    def test_a_trigger_a_response_cannot_carry_is_refused_before_the_run(self, app, route, trigger):
        response = self._post(app, route, '{"prompt": "go", "context": {"trigger": ' + trigger + "}}")
        assert response.status_code == 400, response.text
        assert "a response can carry" in response.json()["detail"]
        assert fixture().WRITES == []  # no job ran

    @pytest.mark.parametrize(
        "body",
        [
            '{"prompt": "go", "context": {"id": "run-\\ud800"}}',
            '{"prompt": "go", "context": {"tool_policy": ["write", "\\udc80"]}}',
            '{"prompt": "go", "run_context": {"parent_id": "p\\ud800"}}',
        ],
        ids=["id", "policy", "legacy key"],
    )
    def test_what_runs_answer_cannot_carry_is_refused_before_the_run(self, app, body):
        """/run answers with the run's output, which holds its ids and tool policy: before, a 500 after the
        tools had acted."""
        response = self._post(app, "/run", body)
        assert response.status_code == 400, response.text
        assert fixture().WRITES == []

    def test_what_answers_do_not_echo_is_taken_as_before(self, app):
        """A context key no answer holds, and /stream, which writes NaN and escapes a lone surrogate."""
        ran = self._post(app, "/run", '{"prompt": "go", "context": {"client_hint": NaN}}')
        assert ran.status_code == 200 and fixture().WRITES == ["write"]
        # An input: its echo is dumped (NaN comes back as null), so the answer carries it, as on main.
        dumped = self._post(app, "/run", '{"prompt": "go", "temperature": NaN}')
        assert dumped.status_code == 200 and dumped.json()["input"]["temperature"] is None
        streamed = self._post(app, "/stream", '{"prompt": "go \\ud800", "context": {"id": "run-\\ud800"}}')
        assert streamed.status_code == 200 and fixture().WRITES == ["write", "write", "write"]

    def test_a_trigger_is_on_the_output(self, app):
        trigger = {"kind": "routine", "routine_id": "r1", "note": "ñ"}
        response = TestClient(app).post("/run", json={"prompt": "go", "context": {"trigger": trigger}})
        assert response.status_code == 200, response.text
        assert response.json()["metadata"]["trigger"] == trigger


class TestContextToolPolicy:
    """``context.tool_policy`` on ``/run`` and ``/stream``: the tools the run's agents offer their models."""

    @pytest.fixture
    def app(self, monkeypatch):
        import_spec = ImportSpec(
            path=Path(__file__).parent / "fixtures" / "policy_agent_fixture.py", target="policy_agent"
        )
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{import_spec.path}::{import_spec.target}")
        app = create_app()
        app.state.runnable = import_spec.load()
        app.state.job_store = JobStore()
        fixture().WRITES.clear()
        fixture().DONE.clear()
        return app

    @pytest.mark.parametrize("field", ["context", "run_context"])
    def test_request_context_uses_runnable_trace_store(self, app, field, monkeypatch):
        from timbal.state.tracing.providers import InMemoryTracingProvider

        store = InMemoryTracingProvider.configured(_storage={})
        monkeypatch.setattr(app.state.runnable, "tracing_provider", store)
        client = TestClient(app)
        parent, card = _pause_read_only_gate(client, field)
        assert parent in store._storage

        def resume(run_id):
            response = client.post(
                "/run", json={"prompt": "gate", "resume": {card: True}, field: {"id": run_id, "parent_id": parent}}
            )
            assert response.status_code == 200, response.text
            assert store._storage[run_id].parent_id == parent
            return response.json()["status"]

        assert resume("request-id")["code"] == "success"
        assert resume("duplicate")["reason"] == "approval_already_claimed"
        assert fixture().WRITES == []  # Both requests inherited the paused run's read-only policy.

    @pytest.mark.parametrize(
        ("context", "ran"),
        [
            ({}, ["write"]),
            ({"tool_policy": None}, ["write"]),
            ({"tool_policy": "read_only"}, []),
            ({"tool_policy": ["peek"]}, []),
            ({"tool_policy": ["write"]}, ["write"]),
            ({"tool_policy": []}, []),  # no tools at all: think and answer only
        ],
    )
    def test_run_applies_the_policy(self, app, context, ran):
        response = TestClient(app).post("/run", json={"prompt": "go", "context": context})
        assert response.status_code == 200, response.text
        assert response.json()["status"]["code"] == "success"
        assert fixture().WRITES == ran

    def test_stream_applies_the_policy(self, app):
        response = TestClient(app).post("/stream", json={"prompt": "go", "context": {"tool_policy": "read_only"}})
        assert response.status_code == 200
        assert fixture().WRITES == []

    @pytest.mark.parametrize(("context", "ran"), [({}, ["write"]), ({"tool_policy": "read_only"}, [])])
    def test_an_agent_started_inside_an_allowed_tool_keeps_the_policy(self, app, context, ran):
        response = TestClient(app).post("/run", json={"prompt": "deep", "context": context})
        assert response.status_code == 200, response.text
        assert fixture().DONE == ["peek_deep"]
        assert fixture().WRITES == ran

    @pytest.mark.parametrize(("context", "ran"), [({}, ["write"]), ({"tool_policy": "read_only"}, [])])
    def test_a_background_task_keeps_the_policy(self, app, context, ran):
        with TestClient(app) as client:
            response = client.post("/run", json={"prompt": "spawn", "context": context})
            assert response.status_code == 200, response.text
            deadline = time.monotonic() + 5
            while "spawn" not in fixture().DONE and time.monotonic() < deadline:
                time.sleep(0.02)
        assert fixture().DONE == ["spawn"]
        assert fixture().WRITES == ran

    @pytest.mark.parametrize(("policy", "recorded"), [("read_only", "read_only"), (["peek"], ["peek"])])
    def test_the_enforced_policy_is_recorded_on_the_agent_span(self, app, policy, recorded):
        import asyncio

        from timbal.state.context import RunContext
        from timbal.state.tracing.providers import InMemoryTracingProvider

        body = TestClient(app).post("/run", json={"prompt": "peek", "context": {"tool_policy": policy}}).json()
        trace = asyncio.run(RunContext(tracing_provider=InMemoryTracingProvider)._get_parent_trace(body["run_id"]))
        root = next(span for span in trace.values() if span.parent_call_id is None)
        assert root.metadata["tool_policy"] == recorded
        allowed = set(root.metadata["tool_policy_allowed"])
        assert "policy_agent.peek" in allowed and "policy_agent.write" not in allowed

    def test_healthcheck_advertises_the_capability(self, app):
        response = TestClient(app).get("/healthcheck")
        assert response.status_code == 204
        assert "context.tool_policy" in response.headers["x-timbal-capabilities"].split(",")
        assert response.headers["x-timbal-version"] == __version__

    def test_meta_lists_the_capabilities(self, app):
        response = TestClient(app).get("/meta")
        assert response.status_code == 200
        assert response.json() == {"version": __version__, "capabilities": ["context.tool_policy", "context.require_new"]}

    @pytest.mark.parametrize(
        ("context", "header"),
        [
            ({}, None),
            ({"tool_policy": None}, None),
            ({"tool_policy": "read_only"}, "read_only"),
            ({"tool_policy": ["peek"]}, "names"),
        ],
    )
    @pytest.mark.parametrize("route", ["/run", "/stream"])
    def test_an_applied_policy_is_confirmed_on_the_response(self, app, route, context, header):
        response = TestClient(app).post(route, json={"prompt": "go", "context": context})
        assert response.status_code == 200
        assert response.headers.get("x-timbal-tool-policy") == header

    @pytest.mark.parametrize(
        ("method", "route", "body"),
        [
            ("GET", "/healthcheck", None),
            ("POST", "/run", {"prompt": "go", "context": {"tool_policy": "read_only"}}),
            ("POST", "/stream", {"prompt": "go", "context": {"tool_policy": "read_only"}}),
        ],
    )
    def test_a_browser_on_another_origin_can_read_the_headers(self, app, method, route, body):
        response = TestClient(app).request(method, route, json=body, headers={"Origin": "https://app.example"})
        exposed = {name.strip().lower() for name in response.headers["access-control-expose-headers"].split(",")}
        assert {"x-timbal-tool-policy", "x-timbal-version", "x-timbal-capabilities"} <= exposed

    @pytest.mark.parametrize("policy", ["everything", 3, [1, 2], {"names": ["peek"]}])
    @pytest.mark.parametrize("route", ["/run", "/stream"])
    def test_an_invalid_policy_is_a_400(self, app, route, policy):
        response = TestClient(app).post(route, json={"prompt": "go", "context": {"tool_policy": policy}})
        assert response.status_code == 400
        assert "tool_policy" in response.json()["detail"]
        assert fixture().WRITES == []

    @pytest.mark.parametrize(
        ("resume_context", "ran", "header"),
        [
            ({}, [], "read_only"),  # left out: the paused run's policy
            ({"tool_policy": None}, ["write"], None),  # named: the caller's
            ({"tool_policy": ["write"]}, ["write"], "names"),
        ],
    )
    @pytest.mark.parametrize("route", ["/run", "/stream"])
    def test_a_resume_that_leaves_the_policy_out_keeps_the_paused_runs(
        self, app, route, resume_context, ran, header
    ):
        client = TestClient(app)
        run_id, approval_id = _pause_read_only_gate(client)

        response = client.post(
            route,
            json={"prompt": "gate", "resume": {approval_id: True}, "context": {"parent_id": run_id, **resume_context}},
        )
        assert response.status_code == 200, response.text
        assert response.headers.get("X-Timbal-Tool-Policy") == header
        assert fixture().WRITES == ran

    @pytest.mark.parametrize("route", ["/run", "/stream"])
    def test_a_resume_whose_paused_run_cannot_be_read_is_a_retryable_503(self, app, route, monkeypatch):
        """A failed read must not turn into "all tools": the resume is refused before any job starts."""
        from timbal.state.tracing.providers import InMemoryTracingProvider

        client = TestClient(app)
        run_id, approval_id = _pause_read_only_gate(client)
        original = InMemoryTracingProvider.get_strict.__func__
        failures = [OSError("tracing blip")]

        async def flaky(cls, run_context):
            if failures:
                raise failures.pop()
            return await original(cls, run_context)

        monkeypatch.setattr(InMemoryTracingProvider, "get_strict", classmethod(flaky))
        body = {"prompt": "gate", "resume": {approval_id: True}, "context": {"parent_id": run_id}}

        jobs_before = len(app.state.job_store._jobs)
        refused = client.post(route, json=body)
        assert refused.status_code == 503, refused.text
        assert refused.headers["Retry-After"] == "1"
        assert "tool_policy" in refused.json()["detail"]
        assert len(app.state.job_store._jobs) == jobs_before  # refused before any job started

        retried = client.post(route, json=body)
        assert retried.status_code == 200, retried.text
        assert retried.headers.get("X-Timbal-Tool-Policy") == "read_only"
        assert fixture().WRITES == []


def _pause_read_only_gate(client, field="context") -> tuple[str, str]:
    """Run the fixture's ``gate`` prompt read-only until it pauses for approval: ``(run_id, approval_id)``."""
    import json

    paused = client.post("/stream", json={"prompt": "gate", field: {"tool_policy": "read_only"}})
    events = [json.loads(line[len("data: ") :]) for line in paused.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["status"]["reason"] == "approval_required"
    return events[0]["run_id"], next(e["approval_id"] for e in events if e.get("approval_id"))


class TestRequireNew:
    """``context.require_new``: a caller-chosen id is refused once this server knows it, finished or not."""

    @pytest.fixture
    def client(self, monkeypatch):
        import_spec = ImportSpec(
            path=Path(__file__).parent / "fixtures" / "policy_agent_fixture.py", target="policy_agent"
        )
        monkeypatch.setenv("TIMBAL_RUNNABLE", f"{import_spec.path}::{import_spec.target}")
        app = create_app()
        app.state.runnable = import_spec.load()
        app.state.job_store = JobStore()
        return TestClient(app)

    @pytest.mark.parametrize("route", ["/run", "/stream"])
    def test_a_finished_run_id_is_refused(self, client, route):
        context = {"id": f"fire{route.replace('/', '-')}", "require_new": True, "tool_policy": "read_only"}
        assert client.post(route, json={"prompt": "peek", "context": context}).status_code == 200
        again = client.post(route, json={"prompt": "peek", "context": context})
        assert again.status_code == 409
        assert "finished" in again.json()["detail"]

    def test_without_it_a_finished_id_runs_again_as_before(self, client):
        context = {"id": "reused", "tool_policy": "read_only"}
        assert client.post("/run", json={"prompt": "peek", "context": context}).status_code == 200
        assert client.post("/run", json={"prompt": "peek", "context": context}).status_code == 200

    def test_it_must_be_a_boolean(self, client):
        response = client.post("/run", json={"prompt": "peek", "context": {"id": "x", "require_new": "yes"}})
        assert response.status_code == 400
        assert "require_new" in response.json()["detail"]


def fixture():
    """The fixture module ``ImportSpec`` loaded (under a name of its own)."""
    return next(m for name, m in list(sys.modules.items()) if name.endswith("policy_agent_fixture"))
