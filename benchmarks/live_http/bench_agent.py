"""Runnable loaded by the real Timbal CLI, once per benchmark process."""

import os
import sys
from pathlib import Path

from timbal import Agent

model = os.environ["BENCH_MODEL"]


def lookup_ticket() -> str:
    """Return the verification code for the test ticket."""
    return "PINE 842"


tools = [lookup_ticket] if os.getenv("BENCH_TOOL") else []
if model == "offline":
    from timbal.core.test_model import TestModel

    model = TestModel(responses=["TIMBAL OK"])

agent = Agent(
    name="probe",
    model=model,
    max_tokens=96,
    max_iter=2,
    on_max_iter="error",
    tools=tools,
    tracing_provider=None,
)
Path("loaded").write_text(",".join(name for name in ("openai", "anthropic") if name in sys.modules))
