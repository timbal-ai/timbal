"""Summarize stress_history dispatch probes, separating fresh from reused cancel connections."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def percentiles(values):
    ordered = sorted(values)
    return {f"p{p}": round(ordered[math.ceil(p * len(ordered) / 100) - 1], 3) for p in (50, 95)}


def summarize_dispatch(trials):
    """Pool individual cancellations. Each interval comes from a single request."""
    groups = {name: defaultdict(list) for name in ("all", "fresh", "reused")}
    for trial in trials:
        if trial["cancel_profile"] not in ("dispatch", "callbacks"):
            raise ValueError("Run stress_history.py with --cancel-profile dispatch")
        for wave in trial["waves"]:
            samples = wave["samples_ms"]
            keys = ("write", "dispatch", "unwind", "disconnect", "cancel_upstream", "cancel_204", "cancel_eof", "gc")
            for checkpoint, *values in zip(wave["checkpoints"], *(samples[key] for key in keys), strict=True):
                times = dict(zip(keys, values, strict=True))
                read = checkpoint["read_ms"]
                fresh = checkpoint["fresh"]
                if read is None or (fresh and checkpoint.get("made_ms") is None):
                    raise ValueError("Missing connection or first read probe. Rerun with --cancel-profile dispatch")
                if fresh:
                    # Signed offset. Uvicorn may call connection_made before HTTPX starts writing.
                    times["write_to_connection_made"] = checkpoint["made_ms"]
                    times["connection_made_to_read"] = read - checkpoint["made_ms"]
                times["write_to_read"] = read
                times["read_to_cancel_job"] = times["dispatch"] - read
                for group in (groups["all"], groups["fresh" if fresh else "reused"]):
                    for key, value in times.items():
                        group[key].append(value)
    return {
        name: {
            "count": len(group["dispatch"]),
            "overlapping_full_gc": sum(value > 0 for value in group["gc"]),
            "ms": {key: percentiles(values) for key, values in group.items()},
        }
        for name, group in groups.items()
        if group
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(summarize_dispatch(json.loads(f.read_text()) for f in args.trials), indent=2))  # noqa: T201
