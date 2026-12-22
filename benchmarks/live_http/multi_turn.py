"""Measure the trace cost of a growing tool conversation in a fresh Python process per arm."""

import argparse
import asyncio
import gzip
import hashlib
import json
import logging
import os
import random
import time
from collections import Counter
from copy import copy
from pathlib import Path

import httpx
import psutil
import structlog
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.platform._http_session import platform_http_session
from timbal.state import set_call_id, set_parent_call_id, set_run_context
from timbal.state.config_loader import resolve_platform_config
from timbal.state.context import RunContext
from timbal.state.tracing import uploads
from timbal.state.tracing.providers import platform
from timbal.state.tracing.providers.in_memory import InMemoryTracingProvider as Memory
from timbal.state.tracing.providers.platform import PlatformTracingProvider as Platform
from timbal.state.tracing.trace import Trace
from timbal.types.content import ToolUseContent
from timbal.types.message import Message


def records(index, size):
    rng = random.Random(index)
    rows = []
    length = 0
    while length < size:
        rows.append(
            f"{index:04} | {rng.getrandbits(96):024x} | region-{rng.randrange(16):02} | "
            f"shipped {rng.randrange(500)} items | amount {rng.randrange(1000000) / 100:.2f} USD | verified\n"
        )
        length += len(rows[-1])
    return "".join(rows)[:size]


def compact_model_span(span):
    """Experimental storage view. Retain the agent history but omit model input messages."""
    saved = copy(span)
    saved._trace_view = None
    for attr in ("input", "_input_dump"):
        value = getattr(span, attr, None)
        if isinstance(value, dict) and "messages" in value:
            setattr(saved, attr, {k: v for k, v in value.items() if k != "messages"})
    saved.metadata = {**span.metadata, "messages_omitted": True}
    return saved


class ReadOnce(Platform):
    """Benchmark only. In this serial fixture the parent cannot change between session and history reads."""

    @classmethod
    async def get(cls, run_context):
        if platform._WHOLE_TRACE.get():
            return await super().get(run_context)
        saved = run_context.__dict__.pop("_measured_parent", None)
        if saved is not None:
            parent_id, trace = saved
            assert run_context.parent_id == parent_id
            return trace
        trace = await super().get(run_context)
        assert trace is not None
        root = trace[trace._root_call_id]
        assert root.t1 and root.status["code"] == "success" and root.session is None
        run_context.__dict__["_measured_parent"] = (run_context.parent_id, trace)
        return trace


class Conversation:
    def __init__(self, provider, turns, steps, size, delay):
        self.steps = steps
        self.payloads = [records(i, size) for i in range(turns * steps)]
        self.executed = []
        self.calls = []
        self.delay = delay
        self.previous = []
        self.parent = None
        self.agent = Agent(
            name="synthetic_trace_benchmark",
            model=TestModel(handler=self.respond),
            tools=[
                Tool(name="lookup", handler=self.tool, read_only=True),
                Tool(name="record", handler=self.tool, read_only=False),
            ],
            max_iter=steps + 2,
            tracing_provider=provider,
        )
        self.provider = provider

    def respond(self, messages):
        self.calls.append((time.perf_counter(), len(messages)))
        step = len(self.calls) - 1
        if step == self.steps:
            return f"Finished synthetic report {self.turn}."
        index = self.turn * self.steps + step
        return Message(
            role="assistant",
            content=[
                ToolUseContent(id=f"call_{index}", name="record" if step % 3 == 2 else "lookup", input={"index": index})
            ],
            stop_reason="tool_use",
        )

    async def tool(self, index: int) -> str:
        if self.delay:
            await asyncio.sleep(self.delay / 1000)
        self.executed.append(index)
        return self.payloads[index]

    async def run(self, turn, config):
        self.calls.clear()
        self.turn = turn
        prompt = f"Synthetic benchmark. Prepare report {turn}."
        ctx = RunContext(parent_id=self.parent, tracing_provider=self.provider, platform_config=config)
        set_run_context(ctx)
        set_call_id(None)
        set_parent_call_id(None)
        inputs = {"messages": [*self.previous, Message.validate(prompt)]} if self.previous else {"prompt": prompt}
        cpu = time.process_time()
        start = time.perf_counter()
        async with platform_http_session(share_trace_pool=True):
            out = await self.agent(**inputs).collect()
        end = time.perf_counter()
        stats = dict(wall_ms=(end - start) * 1000, cpu_ms=(time.process_time() - cpu) * 1000)
        if out.status.code != "success":
            raise RuntimeError(f"agent failed at turn {turn}: {type(out.error).__name__}")
        assert self.executed == list(range((turn + 1) * self.steps)), self.executed
        assert [n for _, n in self.calls] == [turn * (2 * self.steps + 2) + 1 + i * 2 for i in range(self.steps + 1)], (
            self.calls
        )
        stats.update(first_model_ms=(self.calls[0][0] - start) * 1000, tail_ms=(end - self.calls[-1][0]) * 1000)
        root = ctx.root_span()
        if self.provider is None:
            self.previous = root.memory
        else:
            self.parent = ctx.id
        assert len(root.memory) == (turn + 1) * (2 * self.steps + 2)
        return ctx, stats


def ms(start):
    return (time.perf_counter() - start) * 1000


class Probe:
    """Installed only in a single-conversation worker. Keep the payloads and identifiers out of results."""

    def __init__(self):
        self.reset()
        from timbal.core import agent, runnable, turn_memory

        serialize = runnable.dump_trace

        async def traced(obj):
            start = time.perf_counter()
            result = await serialize(obj)
            self.c["dump_ms"] += ms(start)
            return result

        assert serialize is agent.dump is turn_memory.dump_trace
        agent.dump = runnable.dump_trace = turn_memory.dump_trace = traced
        request = httpx.AsyncClient.request
        encode = platform._encode
        compress = gzip.compress
        pack = platform._gzip
        # Older workers expand before calling the compressor. Newer ones
        # report the logical wire size separately from retained cache bytes.
        wire_size = getattr(platform, "_wire_size", len)
        dump = Trace.model_dump
        save = RunContext._save_trace
        recall = Platform._recall.__func__

        def model_dump(trace):
            start = time.perf_counter()
            result = dump(trace)
            self.c["span_ms"] += ms(start)
            return result

        def encoded(payload):
            start = time.perf_counter()
            body = encode(payload)
            self.c["json_ms"] += ms(start)
            self.c["json_bytes"] += len(body)
            return body

        if hasattr(platform, "_history_snapshot"):
            snapshot = platform._history_snapshot
            expand = platform.HistorySnapshot.expand
            zstd = platform._zstd

            def shared(payload, _encoder):
                start = time.perf_counter()
                result = snapshot(payload, encode)
                self.c["prefix_ms"] += ms(start)
                if result is not None:
                    self.c["shared"] += 1
                    self.c["json_bytes"] += len(result)
                return result

            def expanded(history):
                start = time.perf_counter()
                result = expand(history)
                self.c["expand_ms"] += ms(start)
                return result

            async def packed_zstd(body):
                start = time.perf_counter()
                wire = await zstd(body)
                self.c["zstd_ms"] += ms(start)
                if wire is not None:
                    self.c["body_bytes"] += wire_size(body)
                return wire

            platform._history_snapshot = shared
            platform.HistorySnapshot.expand = expanded
            platform._zstd = packed_zstd

        def compressed(*args, **kwargs):
            start = time.thread_time()
            data = compress(*args, **kwargs)
            self.c["gzip_cpu_ms"] += (time.thread_time() - start) * 1000
            return data

        async def packed(body, *args):
            start = time.perf_counter()
            self.c["body_bytes"] += wire_size(body)
            wire = await pack(body, *args)
            self.c["gzip_ms"] += ms(start)
            return wire

        async def measured(client, method, url, **kwargs):
            start = time.perf_counter()
            res = await request(client, method, url, **kwargs)
            self.c[method.lower() + "_ms"] += ms(start)
            self.c[method.lower()] += 1
            if method == "GET":
                if res.is_success and "select" not in res.request.url.params:
                    self.full_reads.add(res.request.url.path.rsplit("/", 1)[-1])
                self.c["get_decoded_bytes"] += len(res.content)
                self.c["resume_get"] += int(res.request.url.params.get("select") == "resume")
            if method == "PATCH":
                headers = kwargs["headers"]
                self.c["wire_bytes"] += len(kwargs["content"])
                self.c["last_bytes"] = len(kwargs["content"])
                self.c["deltas"] += int(headers["Content-Type"] == platform.DELTA_MEDIA_TYPE)
                encoding = headers.get("Content-Encoding")
                self.c["gzip"] += int(encoding == "gzip")
                self.c["zstd"] += int(encoding == "zstd")
                if not encoding:
                    self.c["body_bytes"] += len(kwargs["content"])
                self.c["ack"] += int(
                    res.is_success
                    and res.headers.get("x-timbal-snapshot") == headers["X-Timbal-Snapshot"]
                    and res.headers.get("x-timbal-snapshot-applied") == "true"
                )
            return res

        async def saved(ctx, *, barrier=False):
            start = time.perf_counter()
            result = await save(ctx, barrier=barrier)
            self.c["saves"] += 1
            self.c["failed"] += int(not result)
            if barrier:
                self.c["barriers"] += 1
                self.c["barrier_ms"] += ms(start)
            return result

        def recalled(cls, key):
            start = time.perf_counter()
            result = recall(cls, key)
            self.c["recall_ms"] += ms(start)
            self.c["hits"] += int(result is not None)
            return result

        Platform._recall = classmethod(recalled)
        RunContext._save_trace = saved
        platform._encode = encoded
        platform._gzip = packed
        Trace.model_dump = model_dump
        gzip.compress = compressed
        httpx.AsyncClient.request = measured

    def reset(self):
        self.c = Counter()
        self.full_reads = set()


def fingerprint(trace):
    spans = trace.model_dump()
    digest = hashlib.sha256()
    for span in sorted(spans, key=lambda s: s["call_id"]):
        assert span["t1"] is not None
        # A deserialized span keeps its memory on the object, without a live agent's _memory_dump.
        span.setdefault("memory", trace[span["call_id"]].memory)
        for key in ("call_id", "parent_call_id", "path", "input", "output", "memory"):
            digest.update(json.dumps(span.get(key), sort_keys=True, ensure_ascii=False).encode())
    return digest.digest()


def rounded(d):
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}


async def main(args):
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
    live = args.mode not in ("off", "memory")
    config = None
    if live:
        if not (args.live and os.getenv("TIMBAL_APP_ID")):
            raise SystemExit("Synthetic platform writes require --live and TIMBAL_APP_ID")
        config = resolve_platform_config()
        if not (config and config.subject and str(config.subject.app_id) == os.environ["TIMBAL_APP_ID"]):
            raise SystemExit("Check your platform profile and app")
        provider = (ReadOnce if args.reuse else Platform).configured(
            **{
                "platform": {},
                "plain": dict(compress=False),
                "checkpoint": dict(store_before_acting=True),
                "batch": dict(initial_flush_delay_s=0.1),
                "batch-checkpoint": dict(store_before_acting=True, initial_flush_delay_s=0.1),
                "end": dict(durability="end"),
            }[args.mode]
        )
        if args.level is not None:
            if not hasattr(Platform, "gzip_level"):
                raise RuntimeError("This build predates gzip_level")
            provider = provider.configured(gzip_level=args.level)
    else:
        provider = Memory if args.mode == "memory" else None
    if args.mode.startswith("batch") and not hasattr(Platform, "initial_flush_delay_s"):
        raise RuntimeError("This build predates initial_flush_delay_s")
    if args.dedup:
        if not hasattr(Platform, "deduplicate_history"):
            raise RuntimeError("This worker needs support for deduplicate_history")
        provider = provider.configured(deduplicate_history=True)
        if args.dedup == "codec":
            platform._history_snapshot = lambda *_: None  # isolate transport alone
    proc = psutil.Process()
    probe = Probe()
    check = []
    data = []
    c = Conversation(provider, args.turns, args.steps, args.size, args.delay)
    if args.compact:
        c.agent._llm._trace_view = compact_model_span
    warm = Conversation(provider, 1, 1, 64, 0)
    await warm.run(0, config)
    assert not uploads.pending_runs()
    warm_patches = probe.c["patch"]
    Platform._recent.clear()
    Memory._storage.clear()
    start_rss = proc.memory_info().rss
    for turn in range(args.turns):
        if args.evict:
            Platform._recent.clear()
        probe.reset()
        ctx, stats = await c.run(turn, config)
        assert "_measured_parent" not in ctx.__dict__
        stats.update(probe.c)
        stats.update(turn=turn + 1, rss=proc.memory_info().rss, cache=sum(len(v) for _, v in Platform._recent.values()))
        assert not probe.c["failed"] and not uploads.pending_runs() and not Platform._retries and not Platform._unsaved
        if live:
            assert probe.c["patch"] == probe.c["ack"] > 0, stats
            if args.level is not None:
                assert probe.c["patch"] == probe.c["gzip"]
        spans = ctx._trace.model_dump()
        assert len(spans) == 2 * args.steps + 2
        history = spans[0]["memory"]
        assert [m["content"][0]["content"][0]["text"] for m in history if m["role"] == "tool"] == c.payloads[
            : (turn + 1) * args.steps
        ]
        stats["history_bytes"] = len(platform._encode(history))
        llms = [s for s in spans if s["path"].endswith(".llm")]
        assert len(llms) == args.steps + 1 and all(("messages" not in s["input"]) == args.compact for s in llms)
        stats["llm_message_bytes"] = sum(
            len(platform._encode(s["input"]["messages"])) for s in llms if "messages" in s["input"]
        )
        del llms
        stats["trace_bytes"] = len(platform._encode(spans))
        if provider:
            check.append((ctx.id, fingerprint(ctx._trace)))
        data.append(rounded(stats))
        print(data[-1], flush=True)  # noqa: T201
        del ctx, spans, history
    Platform._recent.clear()
    probe.reset()
    async with platform_http_session(share_trace_pool=True):
        for run, expected in check:
            reader = RunContext(parent_id=run, tracing_provider=provider, platform_config=config)
            got = await provider.get_strict(reader)
            assert got is not None and fingerprint(got) == expected, "trace mismatch"
    if live:
        assert probe.full_reads == {run for run, _ in check}, "missing full platform read"
        outstanding = await Platform.flush()
        assert not outstanding
    result = dict(
        mode=args.mode,
        dedup=args.dedup,
        compact=args.compact,
        evict=args.evict,
        reuse=args.reuse,
        level=args.level,
        steps=args.steps,
        size=args.size,
        delay=args.delay,
        warm_patches=warm_patches,
        start_rss=start_rss,
        checked=len(check),
        remote_gets=probe.c["get"],
        rows=data,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["off", "memory", "platform", "plain", "checkpoint", "end", "batch", "batch-checkpoint"]
    )
    parser.add_argument("--dedup", choices=("both", "codec"), help="Enable history sharing or isolate the transport")
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--size", type=int, default=8192)
    parser.add_argument("--delay", type=int, default=10, help="Local tool delay in milliseconds")
    parser.add_argument(
        "--level", type=int, choices=range(1, 10), help="Override the platform gzip level for this experiment"
    )
    parser.add_argument("--reuse", action="store_true", help="Model one read per successful, immutable fixture parent")
    parser.add_argument("--evict", action="store_true", help="Evict the platform cache before each user turn")
    parser.add_argument(
        "--compact", action="store_true", help="Experimentally omit LLM span input messages from storage"
    )
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification needs Python assertions")
    if min(args.turns, args.steps, args.size) < 1 or args.delay < 0:
        parser.error("Use positive turns, steps and size and a nonnegative delay")
    if args.mode in ("off", "memory") and (args.level is not None or args.evict or args.reuse):
        parser.error("Level, parent eviction and one-read mode need platform tracing")
    if args.mode == "plain" and args.level is not None:
        parser.error("Plain uploads have no gzip level")
    if args.dedup and (args.compact or args.mode in ("memory", "off") or args.level is not None):
        parser.error("Use --dedup with the full platform trace and default compression settings")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new file in an existing output directory")
    asyncio.run(main(args))
