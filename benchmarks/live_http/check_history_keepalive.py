"""Loopback-only probe of provider HTTP/1.1 reuse at the five-second idle boundary."""

import argparse
import asyncio
import tempfile
import time
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from stress_history import fixture
from timbal.core.llm.openai_http import OpenAIClient


async def trial(home, keepalive, gap, expiry=None):
    async with fixture(home, keepalive) as upstream:
        # Only vary the idle TTL captured by this client's HTTPX factory.
        # Leave the framework, retry behavior, sharding and connection limits alone.
        limits = httpx.Limits if expiry is None else partial(httpx.Limits, keepalive_expiry=expiry)
        with patch.object(httpx, "Limits", limits):
            client = OpenAIClient(
                api_key="test", default_headers={}, base_url=str(upstream.base_url).rstrip("/") + "/v1"
            )

        async def send(i):
            run = uuid4().hex[:-7] + f"000{i:04x}"
            stream = await client.responses.create(
                model="gpt-4.1-mini",
                stream=True,
                input="x" * 122880,
                extra_headers={"x-timbal-run-id": run},
            )
            terminal = None
            try:
                async for event in stream:
                    terminal = event["type"]
            except Exception as exc:
                return (type(exc).__name__, type(exc.__cause__).__name__)
            assert terminal == "response.completed"
            return "complete"

        async def burst():
            return Counter(await asyncio.gather(*(send(i) for i in range(128))))

        try:
            priming = await burst()
            assert priming == {"complete": 128}
            t = time.monotonic()
            await asyncio.sleep(gap)
            idle = time.monotonic() - t
            counts = await burst()
            stats = (await upstream.get("/stats")).json()
            print(keepalive, expiry or 5, round(idle, 3), counts, stats["models"], stats["peers"], flush=True)  # noqa: T201
            assert stats["bad"] == stats["active"] == 0
        finally:
            await client.close()


async def main(short_expiry):
    with tempfile.TemporaryDirectory() as home:
        if short_expiry:
            for expiry in (None, 4):
                for gap in (4.50,) if expiry is None else (4.50, 4.90, 4.95, 4.98, 5.05):
                    await trial(Path(home), 5, gap, expiry)
            return
        for keepalive in (5, 30):
            for gap in (4.90, 4.95, 4.98, 5.05):
                await trial(Path(home), keepalive, gap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--short-expiry", action="store_true", help="Compare the stock pool with a four-second client expiry"
    )
    asyncio.run(main(parser.parse_args().short_expiry))
