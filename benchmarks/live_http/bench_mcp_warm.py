"""Balanced, randomized paired trials of the original MCP burst with individual wave timings."""

import argparse
import contextlib
import itertools
import json
import math
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import time
from importlib.metadata import distributions
from pathlib import Path

PROBE = Path(__file__).with_name("bench_mcp.py").resolve()
COMMAND = [sys.executable, "-SB", str(PROBE)]


def environment(target):
    return dict(
        PATH=os.environ["PATH"], PYTHONPATH=str(target.absolute()), PYTHON_DOTENV_DISABLED="1", NO_PROXY="127.0.0.1"
    )


@contextlib.contextmanager
def fixture(target, parties=0):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = subprocess.Popen(
        [*COMMAND, "serve", str(port), str(parties)], env=environment(target), stdout=subprocess.DEVNULL
    )
    try:
        for _ in range(250):
            if server.poll() is not None:
                raise RuntimeError("HTTP fixture exited during start")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    break
            except OSError:
                time.sleep(0.04)
        else:
            raise TimeoutError("HTTP fixture did not start")
        yield port
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def paired(pairs, left="A", right="B"):
    """Estimate the relative change in the total time of an entire warm run, paired by process."""
    logs = [math.log(row[right]["sum_ms"] / row[left]["sum_ms"]) for row in pairs]

    def relative_order(row):
        return "".join(k for k in row["order"] if k in (left, right))

    rng = random.Random(42)
    boot = sorted(statistics.mean(rng.choices(logs, k=len(logs))) for _ in range(10000))
    return dict(
        change_pct=100 * math.expm1(statistics.mean(logs)),
        interval_pct=[100 * math.expm1(boot[i]) for i in (249, 9749)],
        faster_pairs=sum(x < 0 for x in logs),
        pairs=len(pairs),
        order_pct={
            order: 100
            * math.expm1(statistics.mean(v for r, v in zip(pairs, logs, strict=True) if relative_order(r) == order))
            for order in (left + right, right + left)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("c", type=Path, nargs="?")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--waves", type=int, default=16)
    parser.add_argument("--connections", type=int, default=128)
    parser.add_argument("--seed", type=int, default=9421)
    parser.add_argument("--fresh", action="store_true", help="Restart the fixture for each client process")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {"A": args.a, "B": args.b}
    if args.c:
        paths["C"] = args.c
    permutations = ["".join(order) for order in itertools.permutations(paths)]
    if min(args.rounds, args.connections, args.waves) < 1 or args.rounds % len(permutations):
        parser.error(f"Use positive counts and a multiple of {len(permutations)} rounds for balanced ordering")
    orders = permutations * (args.rounds // len(permutations))
    random.Random(args.seed).shuffle(orders)
    versions = [{d.name: d.version for d in distributions(path=[str(p)])} for p in paths.values()]
    assert "timbal" in versions[0] and all(v == versions[0] for v in versions[1:])
    pairs = []
    out = dict(
        python=platform.python_version(),
        machine=platform.machine(),
        versions=versions[0],
        seed=args.seed,
        connections=args.connections,
        waves=args.waves,
        fresh=args.fresh,
        targets={k: p.name for k, p in paths.items()},
        pairs=pairs,
    )
    with contextlib.nullcontext(None) if args.fresh else fixture(args.a) as shared:
        for i, order in enumerate([permutations[-1], *orders]):
            pair = dict(order=order)
            for label in order:
                with fixture(args.a) if args.fresh else contextlib.nullcontext(shared) as port:
                    cmd = [*COMMAND, "burst", str(port), str(args.connections), str(args.waves)]
                    raw = subprocess.check_output(cmd, env=environment(paths[label]), timeout=120)
                    row = json.loads(raw.splitlines()[-1])
                    assert len(row["waves_ms"]) == args.waves
                    row["sum_ms"] = sum(row["waves_ms"])
                    pair[label] = row
            if i:
                pairs.append(pair)
                args.output.write_text(json.dumps(out, indent=2) + "\n")
                print(i, order, *[round(pair[k]["sum_ms"]) for k in paths], flush=True)  # noqa: T201
    out["paired"] = paired(pairs)
    if "C" in paths:
        out["C_vs_B"] = paired(pairs, "B", "C")
        out["C_vs_A"] = paired(pairs, "A", "C")
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(out["paired"])  # noqa: T201


if __name__ == "__main__":
    main()
