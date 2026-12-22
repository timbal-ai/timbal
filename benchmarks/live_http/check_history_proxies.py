"""Verify stored model inputs against the live calls that produced them, including a cold continuation."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import structlog
from multi_turn import Platform, Probe, fingerprint, records, resolve_platform_config
from timbal import Agent
from timbal.state import RunContext, set_call_id, set_parent_call_id, set_run_context


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).digest()


async def conversation(config, model, probe):
    provider = Platform.configured(platform_config=config, deduplicate_history=True)
    inputs = {}
    bodies = []
    statuses = []
    ran = []
    answer = "FERN 738"

    def ticket_code(ticket: int) -> str:
        """Return the code and audit log for a ticket."""
        ran.append(ticket)
        return f"Code: {answer}\nAudit log:\n" + records(41, 2048)

    agent = Agent(
        name="trace_history_proxy_check",
        model=model,
        max_tokens=256,
        max_iter=3,
        tools=[ticket_code],
        tracing_provider=provider,
    )
    send = httpx.AsyncHTTPTransport.handle_async_request

    async def observe(transport, request):
        if request.method == "POST":
            assert request.url.host == config.host and "/proxies/" in request.url.path
            assert request.headers["x-timbal-run-id"] == ctx.id
            call_id = request.headers["x-timbal-call-id"]
            body = json.loads(request.content)
            assert body["stream"] is True and body["model"] == model.split("/", 1)[1]
            bodies.append(answer in json.dumps(body))
            inputs[call_id] = digest(ctx._trace[call_id].model_dump()["input"])
        res = await send(transport, request)
        if request.method == "POST":
            statuses.append(res.status_code)
        return res

    prompts = [
        "Call ticket_code exactly once for ticket 37. Return only the code, without the audit log.",
        "Without calling any tools, repeat the exact code from the previous result. Return only the code.",
    ]
    parent = None
    verified = 0
    probe.reset()
    with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", observe):
        for prompt in prompts:
            Platform._recent.clear()
            ctx = RunContext(parent_id=parent, tracing_provider=provider, platform_config=config)
            set_run_context(ctx)
            set_call_id(None)
            set_parent_call_id(None)
            out = await agent(prompt=prompt).collect()
            info = (model, verified, statuses, len(bodies), len(inputs), len(ran), probe.c["ack"])
            assert out.status.code == "success", (
                info,
                type(out.error).__name__,
                (out.error or {}).get("type") if isinstance(out.error, dict) else "",
            )
            assert answer in out.output.collect_text(), info
            expected = fingerprint(ctx._trace)
            Platform._recent.clear()
            reader = RunContext(parent_id=ctx.id, tracing_provider=provider, platform_config=config)
            trace = await provider.get_strict(reader)
            assert trace and fingerprint(trace) == expected
            for span in trace.as_records():
                if span.path.endswith(".llm"):
                    assert digest(span.input) == inputs.pop(span.call_id)
                    verified += 1
            parent = ctx.id
    assert not inputs and verified == 3 and ran == [37] and bodies == [False, True, True]
    assert probe.c["patch"] == probe.c["ack"] and probe.c["shared"] > 0
    return dict(
        model=model,
        inputs=verified,
        statuses=statuses,
        tool_calls=len(ran),
        turns=len(prompts),
        patches=probe.c["patch"],
        shared=probe.c["shared"],
        zstd=probe.c["zstd"],
        strict_reads=len(probe.full_reads),
    )


async def main():
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
    config = resolve_platform_config()
    assert config and config.subject and str(config.subject.app_id) == os.environ["TIMBAL_APP_ID"]
    probe = Probe()
    try:
        return [await conversation(config, m, probe) for m in ("openai/gpt-4.1-mini", "anthropic/claude-haiku-4-5")]
    finally:
        await Platform.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (__debug__ and args.live and os.getenv("TIMBAL_APP_ID")):
        parser.error("Use --live with TIMBAL_APP_ID and Python assertions enabled")
    if os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY"):
        parser.error("Unset direct provider keys for this proxy check")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new file in an existing output directory")
    args.output.write_text(json.dumps(asyncio.run(main()), indent=2) + "\n")
