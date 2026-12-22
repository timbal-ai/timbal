"""Opt-in live HTTP checks. Each case starts a real single-worker server."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[3] / "benchmarks/live_http/bench_server.py"


@pytest.mark.integration
@pytest.mark.parametrize("model", ["openai/gpt-4.1-mini", "anthropic/claude-haiku-4-5"])
@pytest.mark.parametrize("tool", [False, True], ids=["stream-and-run", "tool"])
def test_live_http(model, tool):
    key = model.split("/")[0].upper() + "_API_KEY"
    if not os.getenv(key):
        pytest.skip(f"Missing {key}")

    # The benchmark checks the terminal status, text deltas, run IDs and token usage.
    args = ["--tool", "--warm", "0"] if tool else ["--warm", "1"]
    result = subprocess.run(
        [sys.executable, str(BENCH), "--live", model, "--burst", "0", *args],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["loaded_at_start"] == ""
    assert report["cold_stream"]["first_text_ms"] <= report["cold_stream"]["total_ms"]
    if tool:
        assert report["cold_stream"]["usage"]["lookup_ticket:requests"] == 1
    else:
        assert len(report["warm_run"]) == len(report["warm_stream"]) == 1
