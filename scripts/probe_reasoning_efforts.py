#!/usr/bin/env python3
"""Probe which ``reasoning_effort`` values each catalog model accepts.

The router maps a requested effort to one the model takes before sending
(``timbal.core.llm.effort``); this fills the ``reasoning_efforts`` lists it maps
from. Per model: one chat-completions request without an effort, which must
succeed, then the same request once per level in ``EFFORT_ORDER``. Only the
effort differs, so a 400 on a level is that level rejected; 2xx is accepted. Any
other answer (rate limit, 5xx, a baseline that fails) leaves the model unknown,
and nothing is written for it.

    uv run python scripts/probe_reasoning_efforts.py                       # report only
    uv run python scripts/probe_reasoning_efforts.py --provider google     # one provider
    uv run python scripts/probe_reasoning_efforts.py --write               # update models.yaml

Keys come from the environment (``<PROVIDER>_API_KEY`` per the router's
registry), then ``.env``. Accepted levels are real, small requests (``ping``,
``max_tokens`` 2048 so a high effort is not refused for lack of room); rejected
ones cost nothing. Anthropic (Messages API, no effort alias) is not probed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).parent.parent
MODELS_YAML = ROOT / "python/timbal/models.yaml"
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_models import _load_dotenv, _resolve_base_url, _skip_probe_reason  # noqa: E402
from timbal.core.llm.effort import EFFORT_ORDER  # noqa: E402

MAX_TOKENS = 2048
_SKIP_PROVIDERS = {"anthropic"}


@dataclass
class Probe:
    model_id: str
    accepted: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    unknown: str | None = None

    @property
    def efforts(self) -> list[str] | None:
        return None if self.unknown else self.accepted


async def _ask(client: httpx.AsyncClient, url: str, key: str, model: str, token_field: str, effort: str | None):
    payload: dict = {"model": model, "messages": [{"role": "user", "content": "ping"}], "stream": False, token_field: MAX_TOKENS}
    if effort is not None:
        payload["reasoning_effort"] = effort
    return await client.post(url, headers={"Authorization": f"Bearer {key}"}, json=payload)


async def _probe_model(client: httpx.AsyncClient, base_url: str, key: str, m: dict) -> Probe:
    model_id = m["id"]
    api_name = model_id.split("/", 1)[1]
    url = f"{base_url.rstrip('/')}/chat/completions"
    probe = Probe(model_id)
    try:
        token_field = "max_completion_tokens"
        r = await _ask(client, url, key, api_name, token_field, None)
        if r.status_code != 200 and "max_completion_tokens" in r.text:
            token_field = "max_tokens"
            r = await _ask(client, url, key, api_name, token_field, None)
        if r.status_code != 200:
            probe.unknown = f"baseline {r.status_code}: {r.text[:120]}"
            return probe
        for effort in EFFORT_ORDER:
            r = await _ask(client, url, key, api_name, token_field, effort)
            if r.status_code == 200:
                probe.accepted.append(effort)
            elif r.status_code == 400:
                probe.rejected.append(effort)
            else:
                probe.unknown = f"{effort}: {r.status_code} {r.text[:120]}"
                return probe
    except httpx.HTTPError as exc:
        probe.unknown = f"{type(exc).__name__}: {exc}"
    return probe


async def _probe_all(models: list[dict], providers: set[str] | None, only: set[str] | None) -> list[Probe]:
    from timbal.core.llm import _PROVIDERS

    results: list[Probe] = []
    sem = asyncio.Semaphore(4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:

        async def bounded(base_url: str, key: str, m: dict) -> Probe:
            async with sem:
                return await _probe_model(client, base_url, key, m)

        jobs = []
        for m in models:
            provider = m["provider"]
            if only and m["id"] not in only:
                continue
            if providers and provider not in providers:
                continue
            if provider in _SKIP_PROVIDERS or "reasoning" not in (m.get("capabilities") or []):
                continue
            if m.get("dedicated_only") or m.get("requires_activation") or _skip_probe_reason(m):
                continue
            config = _PROVIDERS.get(provider)
            key = os.getenv(config.env_key) if config else None
            base_url = _resolve_base_url(provider, config) if config else None
            if not key or not base_url:
                results.append(Probe(m["id"], unknown=f"no key or base URL for {provider}"))
                continue
            jobs.append(bounded(base_url, key, m))
        results.extend(await asyncio.gather(*jobs))
    return results


def _write(probes: list[Probe]) -> int:
    """Set ``reasoning_efforts`` in each probed model's block, touching only that line."""
    text = MODELS_YAML.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    known = {p.model_id: p.efforts for p in probes if p.efforts is not None}
    out: list[str] = []
    current: str | None = None
    written = 0
    for line in lines:
        start = re.match(r"^- id: (\S+)\s*$", line)
        if start:
            current = start.group(1)
        if current in known and re.match(r"^  reasoning_efforts:", line):
            continue  # replaced below, after capabilities
        out.append(line)
        if current in known and re.match(r"^  capabilities:", line):
            out.append(f"  reasoning_efforts: [{', '.join(known[current])}]\n")
            written += 1
    tmp = MODELS_YAML.with_suffix(".yaml.tmp")
    tmp.write_text("".join(out), encoding="utf-8")
    yaml.safe_load(tmp.read_text(encoding="utf-8"))  # still valid YAML
    tmp.replace(MODELS_YAML)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--provider", action="append", help="Only this provider (repeatable)")
    parser.add_argument("--model", action="append", help="Only this model id (repeatable)")
    parser.add_argument("--write", action="store_true", help="Write reasoning_efforts into models.yaml")
    parser.add_argument("--json", type=Path, help="Also save the raw results here")
    parser.add_argument(
        "--from-json", type=Path, action="append", help="Use results saved by --json instead of probing (repeatable)"
    )
    args = parser.parse_args()

    if args.from_json:
        probes = [Probe(**row) for path in args.from_json for row in json.loads(path.read_text(encoding="utf-8"))]
    else:
        _load_dotenv()
        models = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8")).get("models", [])
        probes = asyncio.run(_probe_all(models, set(args.provider or []) or None, set(args.model or []) or None))
    probes.sort(key=lambda p: p.model_id)
    for p in probes:
        if p.unknown:
            print(f"  ?  {p.model_id}: {p.unknown}")  # noqa: T201
        else:
            print(f"  ok {p.model_id}: accepts [{', '.join(p.accepted)}]; rejects [{', '.join(p.rejected)}]")  # noqa: T201
    if args.json:
        args.json.write_text(json.dumps([p.__dict__ for p in probes], indent=2), encoding="utf-8")
    known = sum(p.efforts is not None for p in probes)
    print(f"\n{known} of {len(probes)} models probed; {len(probes) - known} unknown (not written).")  # noqa: T201
    if args.write:
        print(f"wrote reasoning_efforts for {_write(probes)} models")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
