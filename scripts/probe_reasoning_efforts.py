#!/usr/bin/env python3
"""Probe which ``reasoning_effort`` values each catalog model accepts.

The router maps a requested effort to one the model takes before sending
(``timbal.core.llm.effort``). The probe fills ``reasoning_efforts`` for Chat
Completions or ``responses_reasoning_efforts`` for Responses. Per model: one request to the selected API without an effort, which must
succeed, then the same request once per level in ``EFFORT_ORDER``. Only the
effort differs, so a 400 on a level is that level rejected; 2xx is accepted. Any
other answer (rate limit, 5xx, a baseline that fails) leaves the model unknown,
and nothing is written for it.

    uv run python scripts/probe_reasoning_efforts.py                       # report only
    uv run python scripts/probe_reasoning_efforts.py --provider google     # one provider
    uv run python scripts/probe_reasoning_efforts.py --api responses --provider openai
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
from timbal.core.llm.effort import EFFORT_FIELDS, EFFORT_ORDER, EffortAPI  # noqa: E402

MAX_TOKENS = 2048
_SKIP_PROVIDERS = {"anthropic"}


@dataclass
class Probe:
    model_id: str
    accepted: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    unknown: str | None = None
    api: EffortAPI = "chat_completions"  # Older --json reports contain Chat Completions results.

    @property
    def efforts(self) -> list[str] | None:
        return None if self.unknown else self.accepted


async def _probe_model(client: httpx.AsyncClient, base_url: str, key: str, m: dict, api: EffortAPI) -> Probe:
    model_id = m["id"]
    probe = Probe(model_id, api=api)
    payload: dict = {"model": model_id.split("/", 1)[1], "stream": False}
    if api == "responses":
        endpoint = "responses"
        payload.update(input="ping", max_output_tokens=MAX_TOKENS, store=False)
    else:
        endpoint = "chat/completions"
        payload.update(messages=[{"role": "user", "content": "ping"}], max_completion_tokens=MAX_TOKENS)
    url = f"{base_url.rstrip('/')}/{endpoint}"
    headers = {"Authorization": f"Bearer {key}"}
    try:
        r = await client.post(url, headers=headers, json=payload)
        if api == "chat_completions" and r.status_code != 200 and "max_completion_tokens" in r.text:
            payload["max_tokens"] = payload.pop("max_completion_tokens")
            r = await client.post(url, headers=headers, json=payload)
        if r.status_code != 200:
            probe.unknown = f"baseline {r.status_code}: {r.text[:120]}"
            return probe
        for effort in EFFORT_ORDER:
            effort_param = {"reasoning": {"effort": effort}} if api == "responses" else {"reasoning_effort": effort}
            r = await client.post(url, headers=headers, json={**payload, **effort_param})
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


async def _probe_all(models: list[dict], providers: set[str] | None, only: set[str] | None, api: EffortAPI) -> list[Probe]:
    from timbal.core.llm import _PROVIDERS

    results: list[Probe] = []
    sem = asyncio.Semaphore(4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:

        async def bounded(base_url: str, key: str, m: dict) -> Probe:
            async with sem:
                return await _probe_model(client, base_url, key, m, api)

        jobs = []
        for m in models:
            provider = m["provider"]
            if only and m["id"] not in only:
                continue
            if providers and provider not in providers:
                continue
            if provider in _SKIP_PROVIDERS or "reasoning" not in (m.get("capabilities") or []):
                continue
            if api == "responses" and provider not in ("openai", "xai"):
                continue
            if m.get("dedicated_only") or m.get("requires_activation"):
                continue
            if api == "chat_completions" and _skip_probe_reason(m):
                continue
            config = _PROVIDERS.get(provider)
            key = os.getenv(config.env_key) if config else None
            base_url = _resolve_base_url(provider, config) if config else None
            if not key or not base_url:
                results.append(Probe(m["id"], unknown=f"no key or base URL for {provider}", api=api))
                continue
            jobs.append(bounded(base_url, key, m))
        results.extend(await asyncio.gather(*jobs))
    return results


def _write(probes: list[Probe]) -> int:
    """Update each probed endpoint's effort list and preserve the rest of the catalog."""
    text = MODELS_YAML.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    known: dict[str, dict[str, list[str]]] = {}
    for probe in probes:
        if probe.efforts is not None:
            known.setdefault(probe.model_id, {})[EFFORT_FIELDS[probe.api]] = probe.efforts
    out: list[str] = []
    current: str | None = None
    written = 0
    for line in lines:
        start = re.match(r"^- id: (\S+)\s*$", line)
        if start:
            current = start.group(1)
        fields = known.get(current, {})
        if any(line.startswith(f"  {field}:") for field in fields):
            continue  # replaced below, after capabilities
        out.append(line)
        if fields and line.startswith("  capabilities:"):
            for field, levels in fields.items():
                out.append(f"  {field}: [{', '.join(levels)}]\n")
                written += 1
    tmp = MODELS_YAML.with_suffix(".yaml.tmp")
    tmp.write_text("".join(out), encoding="utf-8")
    yaml.safe_load(tmp.read_text(encoding="utf-8"))  # still valid YAML
    tmp.replace(MODELS_YAML)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--api", choices=EFFORT_FIELDS, default="chat_completions", help="Endpoint to probe")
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
        probes = asyncio.run(_probe_all(models, set(args.provider or []) or None, set(args.model or []) or None, args.api))
    probes.sort(key=lambda p: (p.model_id, p.api))
    for p in probes:
        if p.unknown:
            print(f"  ?  {p.model_id} ({p.api}): {p.unknown}")  # noqa: T201
        else:
            print(f"  ok {p.model_id} ({p.api}): accepts [{', '.join(p.accepted)}]; rejects [{', '.join(p.rejected)}]")  # noqa: T201
    if args.json:
        args.json.write_text(json.dumps([p.__dict__ for p in probes], indent=2), encoding="utf-8")
    known = sum(p.efforts is not None for p in probes)
    print(f"\n{known} of {len(probes)} models probed; {len(probes) - known} unknown (not written).")  # noqa: T201
    if args.write:
        print(f"wrote {_write(probes)} model/API effort lists")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
