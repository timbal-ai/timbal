"""Alternate isolated SDK and HTTPX workers. Each process makes real billable requests."""

import argparse
import asyncio
import json
import platform
import tempfile
from importlib.metadata import distributions
from pathlib import Path

from bench_sdk import capture
from bench_server import KEYS, benchmark, credentials


def packages(target):
    return {d.name.lower(): d.version for d in distributions(path=[str(target)])}


def check_provider(sample, model):
    if not any(k.startswith(model + ":output") and v > 0 for k, v in sample["usage"].items()):
        raise RuntimeError(f"Expected output usage for {model}")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True, help="uv --target directory with the reference build")
    parser.add_argument("--httpx", type=Path, required=True, help="uv --target directory with no provider SDKs")
    parser.add_argument("--live", required=True, metavar="PROVIDER/MODEL")
    parser.add_argument("--then", metavar="PROVIDER/MODEL", help="Run the other provider in the same worker")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--warm", type=int, default=1, help="Additional calls per endpoint per worker")
    parser.add_argument("--burst", type=int, default=0, help="Additional concurrent streams per worker")
    parser.add_argument("--tool", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Capture one billable response and reuse it locally")
    parser.add_argument("--api", choices=("responses", "chat_completions"), default="responses")
    args = parser.parse_args()
    args.preload = None
    provider, _, model = args.live.partition("/")
    if provider not in KEYS or not model or args.pairs < 1 or min(args.warm, args.burst) < 0:
        parser.error("Use openai/MODEL or anthropic/MODEL, positive pairs and nonnegative request counts")
    if provider == "anthropic" and args.api != "responses":
        parser.error("--api selects the OpenAI API only")
    if args.then:
        other, _, other_model = args.then.partition("/")
        if other not in KEYS or other == provider or not other_model or args.replay:
            parser.error("--then requires a different live provider")
    builds = {"sdk": args.sdk, "httpx": args.httpx}
    installed = {name: packages(path) for name, path in builds.items()}
    if not KEYS.keys() <= installed["sdk"].keys() or KEYS.keys() & installed["httpx"].keys():
        parser.error("Expected both SDKs in the reference build and neither in the HTTPX build")
    for dep, version in installed["httpx"].items():
        if installed["sdk"].get(dep) != version:
            parser.error(f"{dep} version mismatch")
    if args.replay:
        if args.api != "responses" or args.tool:
            parser.error("Replay supports plain text on the Responses and Messages APIs")
        key = credentials(args.live, args.env_file)[KEYS[provider]]
        prompt = "Reply with exactly the following text and nothing else: TIMBAL OK"
        body = {"model": model, "stream": True}
        if provider == "anthropic":
            body.update(messages=[{"role": "user", "content": prompt}], max_tokens=96)
        else:
            body.update(input=prompt, max_output_tokens=96, store=False)
        args.replay = await capture(provider, key, body)
        if not args.replay:
            raise RuntimeError("Empty provider response for replay")
    for pair in range(args.pairs):
        for name in ("sdk", "httpx") if pair % 2 == 0 else ("httpx", "sdk"):
            versions = installed[name]
            with tempfile.TemporaryDirectory() as home:
                row = await benchmark(
                    args.live, args, Path(home), target=builds[name], expected_version=versions["timbal"]
                )
            if row["loaded_at_start"]:
                raise RuntimeError("A provider SDK was preloaded")
            samples = [row["cold_stream"], *row["warm_stream"], *row["warm_run"], *row.get("burst_stream", [])]
            for sample in samples:
                check_provider(sample, args.live)
            if args.then:
                check_provider(row["second_stream"], args.then)
            row.update(
                pair=pair + 1,
                implementation=name,
                python=platform.python_version(),
                openai_version=versions.get("openai"),
                anthropic_version=versions.get("anthropic"),
                api="messages" if provider == "anthropic" else args.api,
                tool=args.tool,
                replay_bytes=len(args.replay) if args.replay else 0,
            )
            print(json.dumps(row), flush=True)  # noqa: T201


if __name__ == "__main__":
    asyncio.run(main())
