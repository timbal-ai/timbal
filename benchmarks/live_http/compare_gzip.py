"""Replay the eight final snapshots through gzip offline, always using the same JSON."""

import argparse
import asyncio
import gzip
import json
import logging
import random
import statistics
import time
from pathlib import Path

import structlog
from multi_turn import Conversation, Memory, platform


async def run():
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))
    c = Conversation(Memory, 8, 6, 8192, 0)
    bodies = []
    for turn in range(8):
        ctx, _ = await c.run(turn, None)
        bodies.append(platform._encode({"parent_id": ctx.parent_id, "trace": ctx._trace.model_dump()}))

    levels = [1, 2, 3, 4, 5, 6, 9]
    cpu = {level: [] for level in levels}
    sizes = {}
    rng = random.Random(120)
    for i in range(6):
        rng.shuffle(levels)
        for level in levels:
            start = time.thread_time()
            compressed = [gzip.compress(body, compresslevel=level) for body in bodies]
            elapsed = (time.thread_time() - start) * 1000
            assert list(map(gzip.decompress, compressed)) == bodies
            sizes[level] = sum(map(len, compressed))
            if i:
                cpu[level].append(round(elapsed, 3))
    return dict(
        raw_bytes=sum(map(len, bodies)),
        levels=[
            dict(level=level, bytes=sizes[level], cpu_ms=cpu[level], median_ms=statistics.median(cpu[level]))
            for level in sorted(levels)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.parse_args().output.write_text(json.dumps(asyncio.run(run()), indent=2) + "\n")
