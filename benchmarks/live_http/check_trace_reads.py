"""Read existing platform traces from isolated wheels and compare full and resume payloads."""

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


async def read_traces(identity):
    from timbal.platform import utils
    from timbal.state.config_loader import resolve_platform_config
    from timbal.state.context import RunContext
    from timbal.state.tracing.providers.platform import PlatformTracingProvider as Provider

    config = resolve_platform_config()
    assert config and config.subject and config.subject.app_id
    original = utils._request
    responses = []

    async def observe(**kwargs):
        assert kwargs["method"] == "GET"
        if identity:
            kwargs["headers"] = {**kwargs.get("headers", {}), "Accept-Encoding": "identity"}
        response = await original(**kwargs)
        responses.append(response)
        return response

    records = []
    try:
        with patch.object(utils, "_request", observe):
            for index, run_id in enumerate(os.environ["TIMBAL_TRACE_RUN_IDS"].split(",")):
                context = RunContext(
                    platform_config=config, parent_id=run_id.strip(), tracing_provider=Provider.configured()
                )
                root = None
                for mode, read in (
                    ("full", Provider.get_strict),
                    ("resume", Provider.get),
                    ("strict", Provider.get_strict),
                ):
                    trace = await read(context)
                    assert len(responses) == 1 and trace and trace._root_call_id
                    response = responses.pop()
                    assert response.status_code == 200
                    assert response.request.url.params.get("select") == ("resume" if mode == "resume" else None)
                    if root is None:
                        root = trace._root_call_id
                    assert trace._root_call_id == root
                    data = response.json()
                    assert len(trace.data) == len(data["trace"])
                    # Compare all wire fields belonging to the trace and the reconstructed spans.
                    # Only the parent process sees the digest. The report retains no identifiers or contents.
                    payload = [
                        data["trace"],
                        data.get("parent_id"),
                        data.get("parent_idempotency_key"),
                        trace.parent_id,
                        trace.model_dump(),
                    ]
                    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                    records.append(
                        dict(
                            fixture=index,
                            read=mode,
                            accept=response.request.headers["accept-encoding"],
                            encoding=response.headers.get("content-encoding", "identity"),
                            wire_bytes=response.num_bytes_downloaded,
                            decoded_bytes=len(response.content),
                            spans=len(trace.data),
                            digest=digest,
                        )
                    )
    finally:
        await Provider.flush()
    return dict(zstandard=find_spec("zstandard") is not None, reads=records)


def check(args):
    targets = {"checkpoint": args.checkpoint, "default": args.default, "extra": args.extra, "identity": args.default}
    reference = {}
    report = {}
    for name, target in targets.items():
        env = dict(
            os.environ,
            PYTHONPATH=str(target.resolve()),
            PYTHON_DOTENV_DISABLED="1",
            TIMBAL_TRACE_CACHE_MAX_ENTRIES="0",
            TIMBAL_HTTP_READ_TIMEOUT="30",
        )
        result = subprocess.run(
            [sys.executable, "-SB", __file__, "--worker", name], env=env, capture_output=True, text=True, timeout=120
        )
        if result.returncode:
            raise RuntimeError(f"{name} read failed. Check the profile, app, run IDs and projection support.")
        row = json.loads(result.stdout.splitlines()[-1])
        assert row["zstandard"] == (name in {"checkpoint", "extra"})
        for read in row["reads"]:
            assert ("zstd" in read["accept"]) == row["zstandard"]
            assert read["encoding"] in {v.strip() for v in read["accept"].split(",")} | {"identity"}
            key = read["fixture"], read["read"] == "resume"
            digest = read.pop("digest")
            assert reference.setdefault(key, digest) == digest, f"Trace mismatch for {name} at {key}"
        report[name] = row
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(asyncio.run(read_traces(sys.argv[2] == "identity"))))  # noqa: T201
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for flag in ("checkpoint", "default", "extra", "output"):
            parser.add_argument("--" + flag, type=Path, required=True)
        args = parser.parse_args()
        if not os.getenv("TIMBAL_TRACE_RUN_IDS") or not os.getenv("TIMBAL_APP_ID"):
            parser.error("Set TIMBAL_APP_ID and TIMBAL_TRACE_RUN_IDS to existing immutable test runs")
        check(args)
