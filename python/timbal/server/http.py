import argparse
import asyncio
import contextlib
import json
import os
import re
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import structlog

try:
    import uvicorn
    from fastapi import FastAPI, HTTPException, Request, Response
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse
except ImportError as e:
    raise ImportError(
        "fastapi and uvicorn are required to run the timbal server. Install them with: pip install 'timbal[server]'"
    ) from e
from dotenv import find_dotenv, load_dotenv

from .. import __version__
from ..core.tool_policy import READ_ONLY_POLICY
from ..logs import setup_logging
from ..state import RunContext, set_run_context
from ..state.tracing.providers import TRACING_UNSET
from ..utils import ImportSpec, is_port_in_use, json_response_carries
from .jobs import DEFAULT_READ_LIMIT, Job, JobStore, RunIdInUse
from .voice import merge_voice_config

logger = structlog.get_logger("timbal.server.http")

# Ceiling on `/runs/{run_id}/events` long-polls, matching the platform's other
# `/events` endpoints. Long enough to be worth holding open, short enough to
# stay under the usual proxy idle timeouts.
MAX_WAIT_MS = 30_000


def _event_data(event: str, include_inputs: bool) -> Any:
    data = json.loads(event)
    if not include_inputs and isinstance(data, dict) and data.get("type") == "OUTPUT":
        data.pop("input", None)
    return data


async def _event_streamer(job_id: str, job: Job, include_inputs: bool = True) -> AsyncGenerator[str, None]:
    # `id:` carries the seq so a client reading the stream always knows
    # the cursor to reconnect with, without having to look inside the
    # payload. Reconnection itself goes through
    # `GET /runs/{run_id}/events?after=`: this route is a POST, so it is
    # not reachable by `EventSource` and nothing here consumes
    # `Last-Event-ID`.
    last_seen = 0
    async for seq, event in job.follow():
        last_seen = seq
        # Project only on the way out. Replay keeps the original snapshot, byte
        # budget and cursor. Deltas without an input never need a second decode.
        if not include_inputs and '"input":' in event:
            event = json.dumps(_event_data(event, include_inputs=False))
        yield f"id: {seq}\ndata: {event}\n\n"

    if last_seen < job.last_seq:
        # A reader the log outran (backpressure on a long run) has been
        # cut off mid-stream. Ending the response here is byte-identical
        # to a run that finished cleanly — the exact lie `expired`
        # exists to catch — so say so before closing.
        notice = json.dumps(
            {
                "run_id": job_id,
                "next_cursor": last_seen,
                "done": True,
                "expired": True,
            }
        )
        yield f"event: expired\ndata: {notice}\n\n"


def _stream_encoder(req: Request) -> Any:
    # Require explicit support. Wildcards are common even on clients without
    # streaming Zstandard support.
    weights = {}
    for header in req.headers.getlist("accept-encoding"):
        for item in header.lower().split(","):
            match = re.fullmatch(r"(zstd|identity)(?:\s*;\s*q=(0(?:\.[0-9]{0,3})?|1(?:\.0{0,3})?))?", item.strip())
            if match:
                weights[match[1]] = float(match[2] or 1)
    if not weights.get("zstd") or weights["zstd"] < weights.get("identity", 0):
        return None
    try:
        import zstandard
    except ImportError:
        return None

    # Each live stream owns a compressor. Bound its history to 16 KiB.
    params = zstandard.ZstdCompressionParameters.from_level(1, window_log=14, hash_log=12)
    return zstandard.ZstdCompressor(compression_params=params).chunker(chunk_size=8192)


async def _compressed_events(events: AsyncGenerator[str, None], encoder: Any) -> AsyncGenerator[bytes, None]:
    # One frame per response. Flush every SSE event so even a short first
    # token is readable while the provider is still generating.
    async for event in events:
        for chunk in encoder.compress(event.encode()):
            yield chunk
        for chunk in encoder.flush():
            yield chunk
    for chunk in encoder.finish():
        yield chunk


def _stream_payload(event: Any) -> str:
    # ASCII JSON keeps the wire format and makes len(payload) its byte count.
    return json.dumps(event.model_dump(mode="json"))


def _expired_events(run_id: str, after: int) -> JSONResponse:
    """Terminal but possibly incomplete — the log is not here to replay."""
    return JSONResponse(
        status_code=200,
        content={
            "run_id": run_id,
            "events": [],
            "next_cursor": after,
            "done": True,
            "expired": True,
        },
    )


async def _reap_idle_resources(store: JobStore, stop: asyncio.Event) -> None:
    """Release replay logs and provider sockets even when a worker stops receiving traffic."""
    from ..core.llm.clients import close_idle_clients
    from ..state.tracing.providers.platform import close_idle_trace_pool

    # Match the provider pool's five-second HTTPX keep-alive window.
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=5)
        except TimeoutError:
            store.reap()
            await close_idle_clients(idle_seconds=5)
            await close_idle_trace_pool(idle_seconds=5)
    await close_idle_clients(idle_seconds=0)


@asynccontextmanager
async def lifespan(
    app: FastAPI,
    import_spec: ImportSpec,
) -> AsyncGenerator[None, None]:
    logger.info("loading_runnable", import_spec=import_spec)
    runnable = import_spec.load()
    app.state.runnable = runnable
    # The lifespan flush owns the event loop's trace pool. Other platform calls stay scoped to the job.
    app.state.job_store = JobStore(retain_tasks=False, share_trace_pool=True)
    app.state.voice_config = merge_voice_config(runnable)
    # Serverless voice boxes: serve one session, then exit (env read here at
    # server start — post-CRIU-restore — never at import time).
    from .single_session import init_single_session_guard

    app.state.single_session_guard = init_single_session_guard()
    # Size `auto` from this deployment's own voice config (the turn detector
    # swings the per-session cost ~30x), then say the ceiling out loud rather
    # than leaving an operator to infer it from the first rejection.
    from .capacity import configure_capacity, log_capacity

    configure_capacity(app.state.voice_config)
    log_capacity()
    from .livekit_session import maybe_start_livekit_session

    livekit_task = maybe_start_livekit_session(app)
    # Voice warmup off the boot path: pre-import the voice stack (and pre-load
    # the local turn-detection ONNX models) so the first voice session doesn't
    # pay those costs. Gated on actual voice intent — non-voice deployments
    # must not download/load ONNX models just because timbal[voice] is
    # installed. The playground launcher opts its child servers in via
    # TIMBAL_VOICE_WARMUP=1 (see voice.voice_warmup_intended).
    from ..core.agent import Agent
    from .voice import voice_warmup_intended, warmup_voice_stack

    warmup_task = (
        asyncio.create_task(warmup_voice_stack(app.state.voice_config))
        if isinstance(runnable, Agent) and voice_warmup_intended(runnable)
        else None
    )
    # Durable chat sessions with work waiting (a queued message, a turn the last process died in) go on now.
    from .chat import restore_chat_sessions

    stop_reaper = asyncio.Event()
    reaper = asyncio.create_task(_reap_idle_resources(app.state.job_store, stop_reaper))
    packer = asyncio.create_task(app.state.job_store.pack_finished())
    try:
        # Inside the try: whatever fails here, what startup already began (the voice warmup, the LiveKit
        # driver) is stopped below, not left running in a server that never came up.
        await restore_chat_sessions(app)
        yield
    finally:
        stop_reaper.set()
        packer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await packer
        await reaper
        from .chat import close_chat_sessions

        await close_chat_sessions(app)
        # Buffered trace saves still pending are stored before the process goes.
        from ..state.tracing.uploads import flush_all

        await flush_all()
        if warmup_task is not None and not warmup_task.done():
            warmup_task.cancel()
        if livekit_task is not None and not livekit_task.done():
            livekit_task.cancel()
            # Await the teardown: the driver's finally finalizes the recording
            # and disconnects the room. Cancelling without awaiting hands the
            # still-cleaning task to the loop's shutdown mass-cancel, whose
            # second CancelledError lands mid-finally and skips that cleanup.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await livekit_task
        if app.state.single_session_guard is not None:
            app.state.single_session_guard.shutdown()


CAPABILITIES = ("context.tool_policy", "context.require_new")
"""Request features this server enforces: ``GET /meta``, and ``X-Timbal-Capabilities`` on ``/healthcheck``."""

EXPOSED_HEADERS = ("X-Timbal-Tool-Policy", "X-Timbal-Version", "X-Timbal-Capabilities")
"""Response headers a browser client on another origin may read (CORS hides custom headers unless exposed)."""


def _policy_headers(run_context: RunContext | None) -> dict[str, str] | None:
    """``X-Timbal-Tool-Policy`` on a run that has one: the confirmation that it is enforced."""
    policy = run_context.__dict__.get("_tool_policy") if run_context is not None else None
    if policy is None:
        return None
    if policy == READ_ONLY_POLICY:
        return {"X-Timbal-Tool-Policy": READ_ONLY_POLICY}
    return {"X-Timbal-Tool-Policy": "custom" if callable(policy) else "names"}


def _context_echoed_by_run(req_data: dict) -> dict:
    """What ``/run``'s answer (the run's output event) holds of the request's context as it was sent: its ids,
    tool policy and trigger (an object is stamped on the root, its metadata not dumped). Other context keys are
    kept and never echoed. (The inputs are echoed dumped, NaN as null: they are not this check's.)"""
    raw = req_data.get("context")
    if raw is None:
        raw = req_data.get("run_context")
    if not isinstance(raw, dict):
        return {}
    echoed = {key: raw[key] for key in ("id", "parent_id", "tool_policy") if key in raw}
    if isinstance(raw.get("trigger"), dict):
        echoed["trigger"] = raw["trigger"]
    return echoed


def _tool_policy(value: Any) -> Any:
    """A JSON tool policy: ``"read_only"``, a list of tool names, or ``None``."""
    if value is None or value == READ_ONLY_POLICY:
        return value
    if isinstance(value, list) and all(isinstance(name, str) for name in value):
        return frozenset(value)
    raise HTTPException(
        status_code=400, detail="'context.tool_policy' must be 'read_only', a list of tool names, or null."
    )


async def _paused_run_policy(run_context: RunContext) -> Any:
    """The tool policy of the paused run ``run_context`` resumes (its root span's ``metadata.tool_policy``).

    A resume that does not name a policy must not run with more tools than the run it continues had, so a
    failed read is a retryable ``503`` before any job starts, never "all tools". ``None`` only when there is
    no paused run to keep it from: the parent is not stored (or tracing is off), or did not end paused.
    """
    from ..core.agent import _is_pause
    from ..core.tool_policy import restore_tool_policy

    provider = run_context._tracing_provider
    if provider is None:
        return None
    try:
        trace = await provider.get_strict(run_context)
    except Exception as e:
        logger.warning("Paused run lookup failed", parent_id=run_context.parent_id, error=str(e))
        raise HTTPException(
            status_code=503,
            detail="Could not read the run being resumed to keep its tool policy; retry, "
            "or name 'context.tool_policy' explicitly.",
            headers={"Retry-After": "1"},
        ) from e
    root = trace.get(trace._root_call_id) if trace is not None and trace._root_call_id is not None else None
    if root is None or not _is_pause(root.status):
        return None
    return restore_tool_policy((root.metadata or {}).get("tool_policy"), trace)


def create_app() -> FastAPI:
    """Factory for the FastAPI app. Called by uvicorn in each worker process.

    Reads TIMBAL_RUNNABLE from the environment so that it works as a zero-arg
    factory with uvicorn's ``factory=True`` — required for multi-worker support
    since uvicorn spawns workers via multiprocessing and can't pickle app instances.
    """
    setup_logging()

    raw = os.environ.get("TIMBAL_RUNNABLE")
    if not raw:
        raise RuntimeError("TIMBAL_RUNNABLE environment variable is not set.")
    import_spec = ImportSpec.from_fqn(raw)

    app = FastAPI(lifespan=lambda app: lifespan(app, import_spec))

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=list(EXPOSED_HEADERS),
    )

    from .chat import router as chat_router
    from .rtc import router as rtc_router
    from .telephony import router as telephony_router
    from .voice import router as voice_router

    app.include_router(chat_router)
    app.include_router(voice_router)
    app.include_router(rtc_router)
    app.include_router(telephony_router)

    @app.get("/meta")
    async def meta() -> Response:
        """This server's version and the request features it enforces (``CAPABILITIES``), so a caller can
        check before relying on one: an older SDK ignores what it does not know instead of refusing it."""
        return JSONResponse(status_code=200, content={"version": __version__, "capabilities": list(CAPABILITIES)})

    @app.get("/healthcheck")
    async def healthcheck() -> Response:
        # The same as /meta, for a caller that only probes the health check.
        return Response(
            status_code=204,
            headers={"X-Timbal-Version": __version__, "X-Timbal-Capabilities": ",".join(CAPABILITIES)},
        )

    @app.get("/voice_config")
    async def voice_config() -> Response:
        """The agent's declared ``voice_config``, sparse and JSON-safe.

        For a host that runs the voice session on this agent's behalf (a
        platform media sidecar in the same room) and needs the agent's own
        greeting / language / voice rather than this box's env defaults. See
        :func:`timbal.server.voice.declared_voice_config` for what is withheld.
        """
        from .voice import declared_voice_config

        return JSONResponse(
            status_code=200,
            content={"voice_config": declared_voice_config(app.state.runnable)},
        )

    @app.get("/params_model_schema")
    async def params_model_schema() -> Response:
        params_model_schema = app.state.runnable.params_model_schema
        return JSONResponse(
            status_code=200,
            content=params_model_schema,
        )

    @app.get("/return_model_schema")
    async def return_model_schema() -> Response:
        return_model_schema = app.state.runnable.return_model_schema
        return JSONResponse(
            status_code=200,
            content=return_model_schema,
        )

    def _create_job(run_id: str | None, req_data: dict, replayable: bool = True, require_new: bool = False):
        """Start a job, turning a colliding client-supplied run id into a 409.

        `context.id` is client-controlled, so two requests can name the same
        run. Letting the second overwrite the first would leave the first still
        executing with nothing pointing at it — unreadable, uncancellable, and
        never reaped.
        """
        try:
            return app.state.job_store.create_job(
                app.state.runnable,
                req_data,
                job_id=run_id,
                replayable=replayable,
                require_new=require_new,
                encode_event=_stream_payload if replayable else None,
            )
        except RunIdInUse as e:
            state = "a finished run (context.require_new)" if e.finished else "a running run"
            raise HTTPException(status_code=409, detail=f"Run id '{e.job_id}' is already in use by {state}.") from e

    async def _request_context(req_data: dict) -> tuple[RunContext | None, bool]:
        """The request's ``context`` (or ``run_context``) as the run's context, and ``require_new``.

        ``tool_policy`` narrows the tools every agent in the run offers its model, as for a chat
        session's wake: ``"read_only"``, a list of tool names, or ``null`` (all tools). A resume
        (``resume`` with a ``parent_id``) that leaves it out keeps the policy of the run it resumes.
        ``require_new: true`` refuses (409) an ``id`` this server still knows, finished runs included.
        """
        raw = req_data.pop("context", None)
        if raw is None:
            raw = req_data.pop("run_context", None)
        if raw is None:
            return None, False
        trigger = raw.get("trigger") if isinstance(raw, dict) else None
        if isinstance(trigger, dict) and not json_response_carries(trigger):
            # Stamped on the run's root, so it reaches the output: /run could not encode its answer (a 500 once the
            # tools had acted, and a retry would act again). Refused before any job starts.
            raise HTTPException(
                status_code=400,
                detail="'context.trigger' must be JSON a response can carry: no NaN or Infinity, no lone surrogate.",
            )
        policy, policy_given, require_new = None, False, False
        if isinstance(raw, dict) and ("tool_policy" in raw or "require_new" in raw):
            raw = dict(raw)
            if "tool_policy" in raw:
                policy, policy_given = _tool_policy(raw.pop("tool_policy")), True
            if "require_new" in raw:
                require_new = raw.pop("require_new")
                if not isinstance(require_new, bool):
                    raise HTTPException(status_code=400, detail="'context.require_new' must be a boolean.")
        if isinstance(raw, dict):
            # A plain callable has no provider setting. Keep the usual RunContext default in that case.
            provider = getattr(app.state.runnable, "tracing_provider", TRACING_UNSET)
            raw = {**raw, "tracing_provider": provider}
        run_context = RunContext.model_validate(raw)
        if not policy_given and "resume" in req_data and run_context.parent_id:
            policy = await _paused_run_policy(run_context)
        run_context.__dict__["_tool_policy"] = policy
        return run_context, require_new

    @app.post("/run")
    async def run(req: Request) -> Response:
        req_data = await req.json()
        if not json_response_carries(_context_echoed_by_run(req_data)):
            # The answer is the run's output, which holds the context's ids, tool policy and trigger: one it could
            # not encode would be a 500 once the tools had acted, and a retry would act again. (/stream writes NaN
            # and escapes lone surrogates, so it takes them as it always has.)
            raise HTTPException(
                status_code=400,
                detail="'context' must be JSON a response can carry: no NaN or Infinity, no lone surrogate.",
            )
        run_context, require_new = await _request_context(req_data)
        run_id = None
        if run_context is not None:
            set_run_context(run_context)
            run_id = run_context.id

        # Nothing can reconnect to a `/run`, so its events are dropped as they
        # are consumed instead of being kept for the retention window.
        _, job = _create_job(run_id, req_data, replayable=False, require_new=require_new)

        output_event = None
        last_seen = 0
        async for seq, event in job.follow():
            last_seen = seq
            output_event = event

        if last_seen < job.last_seq:
            # The log was trimmed past this reader, so the last event we hold
            # is not the run's last event. Returning it would report some
            # mid-run event as the final output, which is worse than failing.
            raise HTTPException(
                status_code=500,
                detail=(
                    "The run outpaced this request and its event log was trimmed, "
                    "so the final output was lost. The run itself completed."
                ),
            )

        return JSONResponse(
            status_code=200,
            content=output_event.model_dump() if output_event else None,
            headers=_policy_headers(run_context),
        )

    @app.post("/stream")
    async def stream(req: Request, include_inputs: bool = True, compress: bool = False) -> Response:
        req_data = await req.json()
        run_context, require_new = await _request_context(req_data)
        run_id = None
        if run_context is not None:
            set_run_context(run_context)
            run_id = run_context.id

        # Clients often advertise Zstd automatically. Keep compression opt-in
        # because flushing every event can delay dispatch on busy workers.
        encoder = _stream_encoder(req) if compress else None
        job_id, job = _create_job(run_id, req_data, require_new=require_new)
        events = _event_streamer(job_id, job, include_inputs)
        headers = _policy_headers(run_context) or {}
        if compress:
            headers["Vary"] = "Accept-Encoding"
        if encoder is not None:
            headers["Content-Encoding"] = "zstd"
            return StreamingResponse(
                _compressed_events(events, encoder), media_type="text/event-stream", headers=headers
            )
        return StreamingResponse(events, media_type="text/event-stream", headers=headers)

    @app.get("/runs/{run_id}/events")
    async def run_events(
        run_id: str,
        after: int = 0,
        limit: int = DEFAULT_READ_LIMIT,
        wait_ms: int = 0,
        include_inputs: bool = True,
    ) -> Response:
        """Replay a run's events after a cursor — the reconnect path for `/stream`.

        A dropped connection does not stop the run: the job keeps producing into
        its log. Poll here with the last `seq` seen to collect whatever was
        missed and to keep following (`wait_ms` long-polls instead of spinning).

        `expired` is the one field a client cannot skip. When the log is
        unavailable — reaped after retention, never held by this process,
        belonging to a `/run` that kept no log, or trimmed past the cursor —
        the honest answer looks exactly like a clean end-of-stream (`done:
        true`, no events, the cursor unmoved), so a client that only reads
        `done` stops early and silently loses the tail. `expired: true` means
        *terminal but possibly incomplete*: reconcile from wherever runs are
        persisted rather than trusting this response as the end.

        Note that "never held by this process" covers a run that is alive and
        well in a sibling worker: the log is process-local, so this route is
        only meaningful when runs are pinned to one process.
        """
        job = app.state.job_store.get_job(run_id)
        if job is None or not job.replayable:
            return _expired_events(run_id, after)

        events, next_cursor, done, gapped = job.read(after, limit)
        if gapped:
            return _expired_events(run_id, after)
        if not events and not done and wait_ms > 0:
            await job.wait(after, min(wait_ms, MAX_WAIT_MS) / 1000)
            events, next_cursor, done, gapped = job.read(after, limit)
            if gapped:
                return _expired_events(run_id, after)

        return JSONResponse(
            status_code=200,
            content={
                "run_id": run_id,
                "events": [{"seq": seq, "data": _event_data(event, include_inputs)} for seq, event in events],
                "next_cursor": next_cursor,
                "done": done,
                "expired": False,
            },
        )

    @app.post("/cancel/{run_id}")
    async def cancel(run_id: str) -> Response:
        cancelled = app.state.job_store.cancel_job(run_id)
        if cancelled:
            return Response(status_code=204)
        return JSONResponse(
            status_code=404,
            content={"error": "Job not found or already completed"},
        )

    return app


def run_server_cli(argv: list[str] | None = None) -> None:
    """CLI for the full HTTP server (also used by ``python -m timbal.server``)."""
    parser = argparse.ArgumentParser(description="Timbal HTTP server.")
    parser.add_argument("-v", "--version", action="store_true", help="Show version and exit.")
    parser.add_argument(
        "--import_spec",
        dest="import_spec",
        type=str,
        help="Path to a python module and optional object (format: path/to/file.py::object_name)",
    )
    parser.add_argument(
        "--host",
        dest="host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to.",
    )
    parser.add_argument(
        "--port",
        dest="port",
        type=int,
        default=4444,
        help="Port to bind to.",
    )
    parser.add_argument(
        "--workers",
        dest="workers",
        type=int,
        default=1,
        help="Number of worker processes. Defaults to number of CPUs, or 1 if using a GPU.",
    )
    args = parser.parse_args(argv)

    if args.version:
        print(f"timbal.server.http {__version__}")  # noqa: T201
        sys.exit(0)

    # Walk up from cwd so a playground child whose cwd is ``examples/`` still
    # loads the repo-root ``.env`` (OPENAI_API_KEY for GPT-Live, etc.).
    load_dotenv(find_dotenv(usecwd=True))

    # We can overwrite the env configuration with the --import_spec flag
    import_spec = args.import_spec
    if not import_spec:
        import_spec = os.getenv("TIMBAL_RUNNABLE")

    if not import_spec:
        print(  # noqa: T201
            "No import spec provided. Set TIMBAL_RUNNABLE env variable or use --import_spec to specify a module to load.",
            file=sys.stderr,
        )
        sys.exit(1)

    import_parts = import_spec.split("::")
    if len(import_parts) != 2:
        print("Invalid import spec format. Use 'path/to/file.py::object_name' or 'path/to/file.py'", file=sys.stderr)  # noqa: T201
        sys.exit(1)

    # Resolve to absolute path so workers can find it.
    import_path = str(Path(import_parts[0]).expanduser().resolve())
    import_spec = f"{import_path}::{import_parts[1]}"

    if is_port_in_use(args.port):
        print(f"Port {args.port} is already in use. Please use a different port.")  # noqa: T201
        sys.exit(1)

    if args.workers > 1:
        # The job store lives in one process's memory, and nothing routes a
        # request to the worker that owns a given run. So `/cancel/{run_id}`
        # 404s and `/runs/{run_id}/events` reports `expired` whenever the
        # request lands on a sibling — for a run that is alive and fine.
        logger.warning(
            "multi_worker_runs_are_not_addressable_across_workers",
            workers=args.workers,
            detail=(
                "Run cancellation and event replay are process-local. With more than one "
                "worker, /cancel/{run_id} and /runs/{run_id}/events only work when the "
                "request happens to reach the worker running that run. Use a single worker, "
                "or pin runs to a worker at the load balancer."
            ),
        )

    os.environ["TIMBAL_RUNNABLE"] = import_spec
    # The voice session cap counts per process, while the CPU it sizes itself
    # from is the whole container's — a worker needs to know how many ways that
    # quota is split. See `server.capacity`.
    os.environ["TIMBAL_SERVER_WORKERS"] = str(max(1, args.workers))
    uvicorn.run(
        "timbal.server.http:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_config=None,
    )


if __name__ == "__main__":
    run_server_cli()
