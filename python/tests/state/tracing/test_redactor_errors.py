"""A trace redactor that raises: the save fails closed, and nothing logged quotes what it was scrubbing.

A redactor that fails on a value can name it in its message (``ValueError(f"cannot scrub {text}")``). Every
save's failure is logged with the error's text (``RunContext._save_trace``, a buffered upload, the shutdown
flush), so ``put()`` hands them an error that names the redactor's exception class and nothing of its message.
"""

import asyncio
import copy
import logging
import pickle
import time
import traceback

import pytest
import structlog
from structlog.testing import capture_logs
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.state import RunContext, get_run_context, set_run_context
from timbal.state.tracing import uploads
from timbal.state.tracing.providers import TraceRedactionError
from timbal.state.tracing.providers.base import TracingProvider
from timbal.state.tracing.span import Span
from timbal.types.content import ToolUseContent
from timbal.types.message import Message

MARKER = "sk-redactor-leak-7f3a91"


def failing_redactor(value):
    """Scrubs nothing: raises on the first string holding the secret, quoting it as a careless redactor would."""
    if isinstance(value, str):
        if MARKER in value:
            raise ValueError(f"cannot scrub {value!r}")
        return value
    if isinstance(value, dict):
        return {key: failing_redactor(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [failing_redactor(item) for item in value]
    return value


def make_storage(redactor=failing_redactor, **config):
    class Storage(TracingProvider):
        stored: list[str] = []

        @classmethod
        async def get(cls, _run_context):
            return None

        @classmethod
        async def _store(cls, run_context):
            cls.stored.append(run_context.id)

    Storage.stored = []
    return Storage.configured(_trace_redactor=redactor, **config)


@pytest.fixture
def logged(monkeypatch, caplog):
    """Every structlog entry of the test (and, through ``caplog``, every stdlib record).

    The run's own START/OUTPUT events are not logged here (``TIMBAL_LOG_EVENTS``, read when the agent is made):
    they log the live run's input as given, which a trace redactor does not cover (it scrubs what is stored).
    """
    monkeypatch.setenv("TIMBAL_LOG_EVENTS", "")
    caplog.set_level(logging.DEBUG)
    with capture_logs() as entries:
        # uploads logs through a module-level logger, which a process that set logging up may have cached with
        # that configuration's processors, out of capture_logs' reach: one made now binds under the capture.
        monkeypatch.setattr(uploads, "logger", structlog.get_logger("timbal.state.tracing.uploads"))
        yield entries


@pytest.fixture(autouse=True)
def isolated_uploads(monkeypatch):
    monkeypatch.delenv(uploads.DURABILITY_ENV, raising=False)
    monkeypatch.delenv(uploads.METRICS_ENV, raising=False)
    previous = uploads._reset_for_tests()
    yield
    # A redactor that always raises leaves a buffered run pending, its drain retrying with backoff.
    for run in uploads._RUNS.values():
        if run.task is not None:
            run.task.cancel()
    uploads._RUNS.clear()
    uploads._RUNS.update(previous)


def assert_nothing_quotes_the_secret(entries, caplog):
    assert entries, "nothing was logged: the failure paths this checks were not reached"
    assert not [entry for entry in entries if MARKER in repr(entry)]
    assert MARKER not in caplog.text


def events(entries) -> list[str]:
    return [entry["event"] for entry in entries]


async def until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.005)


async def run_agent(provider, responses, tools=()):
    original = get_run_context()
    run_context = RunContext(tracing_provider=provider)
    try:
        set_run_context(run_context)
        agent = Agent(name="worker", model=TestModel(responses=responses), tools=list(tools), tracing_provider=provider)
        output = await agent(prompt=f"my api key is {MARKER}").collect()
    finally:
        set_run_context(original)
    return run_context, output


async def test_the_error_put_raises_names_the_class_and_carries_nothing_of_the_message():
    storage = make_storage()
    run_context = RunContext(tracing_provider=storage)
    run_context._trace["call"] = Span(path="worker", call_id="call", t0=0, input={"prompt": f"key {MARKER}"})

    with pytest.raises(TraceRedactionError) as raised:
        await storage.put(run_context)

    error = raised.value
    assert error.error_type is ValueError
    assert "ValueError" in str(error)
    assert error.__cause__ is None and error.__context__ is None
    assert MARKER not in repr(error)
    assert MARKER not in "".join(traceback.format_exception(error))
    assert storage.stored == []  # fail closed: no unredacted copy stored instead


async def test_in_place_redactor_that_raises_cannot_edit_the_next_save():
    def edit_then_fail(value):
        if isinstance(value, dict) and "nested" in value:
            value["nested"].clear()
            raise ValueError(MARKER)
        return value

    storage = make_storage(redactor=edit_then_fail)
    context = RunContext(tracing_provider=storage)
    span = Span(path="worker", call_id="call", t0=0, metadata={"nested": [MARKER]})
    context._trace["call"] = span
    for _ in range(2):
        with pytest.raises(TraceRedactionError) as raised:
            await storage.put(context)
        assert raised.value.error_type is ValueError
        assert span.metadata["nested"] == [MARKER]
    assert storage.stored == []


async def test_put_preserves_trace_iteration_errors():
    def add_child_during_copy(value):
        # Add a span between iterator steps, as a second thread can do during a save.
        if "child" not in run_context._trace:
            run_context._trace["child"] = Span(path="worker.child", call_id="child", parent_call_id="root", t0=1)
        return value

    storage = make_storage(redactor=add_child_during_copy)
    run_context = RunContext(tracing_provider=storage)
    run_context._trace["root"] = Span(path="worker", call_id="root", t0=0)

    with pytest.raises(RuntimeError, match="dictionary changed size during iteration"):
        await storage.put(run_context)
    assert storage.stored == []


@pytest.mark.parametrize(
    "round_trip", [copy.copy, lambda error: pickle.loads(pickle.dumps(error))], ids=["copy", "pickle"]
)
def test_redaction_error_round_trip(round_trip):
    error = TraceRedactionError(ValueError)
    restored = round_trip(error)

    assert type(restored) is TraceRedactionError
    assert restored.error_type is ValueError
    assert str(restored) == str(error)


async def test_a_sync_save_fails_closed_and_logs_nothing_of_the_redactors_message(logged, caplog):
    storage = make_storage()
    run_context, output = await run_agent(storage, ["done"])

    assert_nothing_quotes_the_secret(logged, caplog)
    assert output.status.code == "success"  # a failed save does not fail the run
    assert output.usage["tracing:save_failed"] >= 1
    assert run_context.__dict__["_trace_unsaved"] is True
    assert storage.stored == []
    failed = [entry for entry in logged if entry["event"].startswith("Trace save failed")]
    assert failed and all("ValueError" in entry["error"] for entry in failed)


async def test_buffered_saves_and_the_flush_fail_closed_and_log_nothing_of_the_redactors_message(logged, caplog):
    storage = make_storage(durability="buffered", flush_interval_s=0.01)

    async def lookup(query: str) -> str:
        # The model call before this one ended mid-run: its save went to the background. Wait for that upload to
        # fail, so the background path is what is checked here, not only the run's end.
        await until(lambda: "Background trace save failed. Retrying..." in events(logged))
        return f"result for {query}"

    call = Message(role="assistant", content=[ToolUseContent(id="call_1", name="lookup", input={"query": "x"})])
    run_context, output = await run_agent(storage, [call, "done"], tools=[lookup])
    await uploads.flush_all(timeout=1.0)  # shutdown: the run is still owed a save

    assert_nothing_quotes_the_secret(logged, caplog)
    assert output.status.code == "success"
    assert output.usage["tracing:save_failed"] >= 2  # the background upload and the run's end
    assert run_context.__dict__["_trace_unsaved"] is True
    assert storage.stored == []
    seen = events(logged)
    for event in ("Background trace save failed. Retrying...", "trace_flush_failed"):
        assert event in seen
    assert any(event.startswith("Trace save failed") for event in seen)
    assert all("ValueError" in entry["error"] for entry in logged if entry.get("error"))
