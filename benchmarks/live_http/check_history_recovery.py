"""Crash a disposable worker mid-tool, recover from platform traces, then approve and resume."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import structlog
from multi_turn import Platform, Probe, records, resolve_platform_config
from timbal import Agent, Tool
from timbal.core.chat_recovery import _tool_calls
from timbal.core.chat_session import ChatSession
from timbal.core.test_model import TestModel
from timbal.state import RunContext
from timbal.state.chat_store import SqliteChatSessionStore
from timbal.types.content import ToolUseContent
from timbal.types.events import ApprovalEvent
from timbal.types.message import Message
from timbal.utils.serialization import _dump_sync

CRASHED = 73
LEASE = 2.0


def digest(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def make_agent(path, provider, die, probe):
    def effect(name):
        with (path / "local-actions").open("a") as out:
            out.write(name + "\n")

    async def lookup(index: int) -> str:
        effect(f"lookup{index}")
        return f"row {index} " + records(index, 49152)

    async def record() -> str:
        effect("record")
        if die:
            # Only the disposable subprocess exits. It cannot flush the run or report the result.
            assert probe.c["ack"] == probe.c["patch"] > 0
            (path / "writer").write_text(
                json.dumps({key: probe.c[key] for key in ("patch", "ack", "gzip", "zstd", "shared")})
            )
            os._exit(CRASHED)
        return "recorded"

    async def approve() -> str:
        effect("approve")
        return "approved"

    def handler(messages):
        with (path / "inputs").open("a") as out:
            out.write(digest(_dump_sync(messages)) + "\n")
        last = max(i for i, m in enumerate(messages) if m.role == "user")
        text = messages[last].collect_text()
        results = sum(m.role == "tool" for m in messages[last + 1 :])
        if "cut off by a server restart" in text:
            (path / "notice").write_text(text)
            return "Recovered without repeating the action."
        if text in ("seed", "interrupt") and not results:
            name, inputs = "lookup", dict(index=int(text == "interrupt"))
        elif text == "interrupt" and results == 1:
            name, inputs = "record", {}
        elif text == "confirm" and not results:
            name, inputs = "approve", {}
        else:
            return "done"
        # Deliberately reuse an ID across different turns.
        call = ToolUseContent(id=f"call_{results}", name=name, input=inputs)
        return Message(role="assistant", content=[call], stop_reason="tool_use")

    return Agent(
        name="synthetic_recovery",
        tracing_provider=provider,
        model=TestModel(handler=handler),
        tools=[
            Tool(name="lookup", handler=lookup, read_only=True),
            Tool(name="record", handler=record),
            Tool(name="approve", handler=approve, requires_approval=True),
        ],
    )


async def finish(session, after=0):
    async for event in session.events(after):
        if isinstance(event, dict) and event.get("kind") == "turn_finished":
            return event
    raise AssertionError("Session ended without a turn")


async def exercise(args, path, die):
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
    config = resolve_platform_config()
    assert config and config.subject and str(config.subject.app_id) == os.environ["TIMBAL_APP_ID"]
    enable = not args.baseline and (die or args.writer_target is None)
    if enable and not hasattr(Platform, "deduplicate_history"):
        raise RuntimeError("The writer needs deduplicate_history support")
    provider = Platform.configured(platform_config=config, deduplicate_history=enable)
    probe = Probe()
    store = SqliteChatSessionStore(path / "session.db")
    store.lease_ttl_s = LEASE
    agent = make_agent(path, provider, die, probe)
    if die:
        session = ChatSession(agent, session_store=store)
        session.send("seed")
        first = await finish(session)
        assert first["status"]["code"] == "success"
        (path / "id").write_text(session.id)
        session.send("interrupt")
        async for event in session.events():
            if isinstance(event, dict) and event.get("kind") == "turn_started" and event["run_id"] != first["run_id"]:
                (path / "runs").write_text(json.dumps([first["run_id"], event["run_id"]]))
        raise AssertionError("Tool did not stop its worker")

    ids = json.loads((path / "runs").read_text())

    async def strict(run_id):
        Platform._recent.clear()
        ctx = RunContext(parent_id=run_id, tracing_provider=provider, platform_config=config)
        ctx.__dict__["_trace"] = await provider.get_strict(ctx)
        assert ctx._trace is not None
        return ctx

    dead = await strict(ids[-1])
    done, unknown = _tool_calls(dead)
    assert len(done) == len(unknown) == 1 and "row 1" in done[0] and "record(" in unknown[0], "tool classification"
    restored = await ChatSession.from_store(agent, store, (path / "id").read_text())
    recovery = await finish(restored, restored.log.forgotten_through)
    assert recovery["status"]["code"] == "success"
    notice = (path / "notice").read_text()
    assert (
        "Completed before the restart" in notice and "Started but not confirmed" in notice and "can only read" in notice
    )
    ids.append(recovery["run_id"])
    Platform._recent.clear()
    restored.send("confirm")
    async for event in restored.events(restored.log.forgotten_through):
        if isinstance(event, ApprovalEvent):
            approval = event
        if isinstance(event, dict) and event.get("kind") == "turn_finished" and event["run_id"] != ids[-1]:
            assert event["parked"]
            ids.append(event["run_id"])
            break
    assert (path / "local-actions").read_text().splitlines() == ["lookup0", "lookup1", "record"]
    Platform._recent.clear()
    restored.resume({approval.approval_id: True})
    async for event in restored.events(restored.log.forgotten_through):
        if isinstance(event, dict) and event.get("kind") == "turn_finished" and event["run_id"] not in ids:
            assert event["status"]["code"] == "success" and not event["parked"]
            ids.append(event["run_id"])
            break
    await restored.close()
    assert (path / "local-actions").read_text().splitlines() == ["lookup0", "lookup1", "record", "approve"]
    assert len(ids) == 5
    seen = []
    for run_id in ids:
        ctx = await strict(run_id)
        seen.extend(digest(span.input["messages"]) for span in ctx._trace.as_records() if span.path.endswith(".llm"))
    expected = (path / "inputs").read_text().splitlines()
    assert seen == expected, (len(seen), len(expected))
    final = json.dumps(ctx.root_span().memory)
    assert "row 0" in final and "row 1" in final and "approved" in final
    assert probe.c["ack"] == probe.c["patch"] > 0
    outstanding = await Platform.flush()
    assert not outstanding
    writer = json.loads((path / "writer").read_text())
    if not args.baseline:
        assert writer["shared"] > 0
    return dict(
        writer=writer,
        reader_patches=probe.c["patch"],
        runs=len(ids),
        inspected_requests=len(seen),
        confirmed=len(done),
        unconfirmed=len(unknown),
        actions=(path / "local-actions").read_text().splitlines(),
        read_only_recovery=True,
        approval_resumed=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument(
        "--writer-target",
        type=Path,
        help="Use a separate installed Timbal directory for the worker and restore on the current unmodified reader",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (__debug__ and args.live and os.getenv("TIMBAL_APP_ID")):
        parser.error("Use --live with TIMBAL_APP_ID and Python assertions enabled")
    if args.writer_target and (args.baseline or not (args.writer_target / "timbal").is_dir()):
        parser.error("Choose either --baseline or an installed worker target")
    if args.worker:
        asyncio.run(asyncio.wait_for(exercise(args, args.worker, True), 60))
        raise AssertionError("Expected disposable worker to exit")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new file in an existing output directory")
    with tempfile.TemporaryDirectory() as tmp:
        env = os.environ.copy()
        if args.writer_target:
            env["PYTHONPATH"] = os.pathsep.join([str(args.writer_target.resolve()), env.get("PYTHONPATH", "")])
        child = subprocess.run([sys.executable, *sys.orig_argv[1:], "--worker", tmp], timeout=75, env=env)
        assert child.returncode == CRASHED, child.returncode
        time.sleep(LEASE + 0.25)
        data = asyncio.run(asyncio.wait_for(exercise(args, Path(tmp), False), 60))
        args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
