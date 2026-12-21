"""Replay a live text-only SSE response through both the SDK and a minimal HTTPX reader."""

import argparse
import asyncio
import json
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import httpx
from bench_server import credentials, elapsed
from httpx_sse import aconnect_sse


def payload(provider, name, count):
    prompt = f"Print the numbers from 1 through {count} in order, separated only by spaces. No other text."
    body = {"model": name, "stream": True}
    if provider == "openai":
        return body | {"input": prompt, "max_output_tokens": 256, "store": False}
    return body | {"messages": [{"role": "user", "content": prompt}], "max_tokens": 256}


async def capture(provider, key, body):
    if provider == "openai":
        url = "https://api.openai.com/v1/responses"
        headers = {"Authorization": f"Bearer {key}"}
    else:
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    async with httpx.AsyncClient(trust_env=False, timeout=45) as client:
        response = await client.post(url, headers=headers, json=body)
        response.raise_for_status()
        return response.content


async def raw_text(client, body):
    parts = []
    complete = False
    async with aconnect_sse(client, "POST", "https://replay.invalid/test", json=body) as source:
        async for message in source.aiter_sse():
            if message.data == "[DONE]":
                break
            event = message.json()
            if event["type"] == "response.output_text.delta":
                parts.append(event["delta"])
            elif event["type"] == "content_block_delta" and event["delta"]["type"] == "text_delta":
                parts.append(event["delta"]["text"])
            elif event["type"] in ("response.completed", "message_stop"):
                complete = True
    if not complete:
        raise RuntimeError("Incomplete HTTPX stream")
    return "".join(parts)


async def sdk_text(resource, body):
    parts = []
    complete = False
    stream = await resource.create(**body)
    async with stream:
        async for event in stream:
            if event.type == "response.output_text.delta":
                parts.append(event.delta)
            elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                parts.append(event.delta.text)
            elif event.type in ("response.completed", "message_stop"):
                complete = True
    if not complete:
        raise RuntimeError("Incomplete SDK stream")
    return "".join(parts)


async def compare(model, env_file, count, repeats):
    provider, name = model.split("/", 1)
    key = next(iter(credentials(model, env_file).values()))
    body = payload(provider, name, count)
    wire = await capture(provider, key, body)

    def replay(_request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(wire))

    async with httpx.AsyncClient(transport=httpx.MockTransport(replay), trust_env=False) as client:
        if provider == "openai":
            from openai import AsyncOpenAI

            resource = AsyncOpenAI(api_key="offline", http_client=client, max_retries=0).responses
        else:
            from anthropic import AsyncAnthropic

            resource = AsyncAnthropic(api_key="offline", http_client=client, max_retries=0).messages

        expected = await raw_text(client, body)
        if expected.split() != [str(i) for i in range(1, count + 1)] or await sdk_text(resource, body) != expected:
            raise RuntimeError("Unexpected or inconsistent replay text")

        measurements = {"sdk": [], "httpx_sse": []}
        paths = [("sdk", sdk_text, resource), ("httpx_sse", raw_text, client)]
        for _ in range(repeats):
            paths.reverse()
            for label, read, source in paths:
                start = time.perf_counter()
                actual = await read(source, body)
                measurements[label].append(elapsed(start))
                if actual != expected:
                    raise RuntimeError("Inconsistent replay")
    return {
        "model": model,
        "sdk_version": version(provider),
        "numbers": count,
        "bytes": len(wire),
        "repeats": repeats,
        "median_ms": {k: statistics.median(v) for k, v in measurements.items()},
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", nargs="+", required=True, metavar="PROVIDER/MODEL", help="One billable call per model"
    )
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--count", type=int, default=50, choices=range(1, 81), metavar="1..80")
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for model in args.live:
        print(json.dumps(await compare(model, args.env_file, args.count, args.repeats)), flush=True)  # noqa: T201


if __name__ == "__main__":
    asyncio.run(main())
