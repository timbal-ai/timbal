"""Interleave fresh CLI servers from three precompiled, isolated target directories."""

import argparse
import asyncio
import json
import platform
import tempfile
from importlib.metadata import distributions
from itertools import permutations
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from bench_server import benchmark


async def run(args):
    targets = {"checkpoint": args.checkpoint, "default": args.default, "extra": args.extra}
    versions = {}
    for name, target in targets.items():
        packages = {dist.name: dist.version for dist in distributions(path=[str(target)])}
        assert ("zstandard" in packages) == (name != "default")
        assert "openai" not in packages and "anthropic" not in packages
        versions[name] = packages.pop("timbal")
        packages.pop("zstandard", None)
        if name == "checkpoint":
            common = packages
        assert common == packages

    options = SimpleNamespace(warm=0, burst=0, tool=False, preload=None, replay=None, api=None)
    rows = []
    orders = list(permutations(targets))
    for index in range(args.rounds):
        for name in orders[index % len(orders)]:
            with tempfile.TemporaryDirectory() as home:
                result = await benchmark(
                    "offline", options, Path(home), target=targets[name], expected_version=versions[name]
                )
            assert not result["loaded_at_start"]
            rows.append(
                dict(
                    install=name,
                    ready_ms=result["ready_ms"],
                    first_stream_ms=result["cold_stream"]["total_ms"],
                    rss_ready_mib=result["rss_ready_mib"],
                    rss_stream_mib=result["rss_cold_mib"],
                )
            )
    medians = {
        name: {
            metric: round(median(row[metric] for row in rows if row["install"] == name), 3)
            for metric in rows[0]
            if metric != "install"
        }
        for name in targets
    }
    return dict(python=platform.python_version(), machine=platform.machine(), medians=medians, samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("checkpoint", "default", "extra"):
        parser.add_argument("--" + label, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Provide a positive number of rounds")
    result = asyncio.run(run(args))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["medians"]))  # noqa: T201
