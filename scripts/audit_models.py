#!/usr/bin/env python3
"""Audit models.yaml against provider APIs and internal consistency rules.

Usage (from repo root):
    uv run python scripts/audit_models.py              # live audit (informational; exit 0)
    uv run python scripts/audit_models.py --offline      # structural checks only (CI-safe)
    uv run python scripts/audit_models.py --strict     # exit 1 on unexpected DEAD models

Loads API keys from the environment (and optionally a repo-root `.env` file).
Models marked ``requires_activation: true`` are allowed to return activation/not-open
errors until the account has enabled them in the provider console.

Models marked ``dedicated_only: true`` are allowed to return non-serverless / dedicated
endpoint errors from providers such as TogetherAI.

Live mode is intentionally lenient by default: billing limits, specialized endpoints
(TTS, native audio, OpenAI Responses-only), and probe limitations are classified as
SKIPPED or IN_CATALOG rather than DEAD. Use ``--strict`` when you want a hard gate on
genuinely unreachable model IDs (mostly useful for OSS provider hygiene).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).parent.parent
MODELS_YAML = ROOT / "python/timbal/models.yaml"
MODELS_PY = ROOT / "python/timbal/core/models.py"
DOCS_MODELS_DIR = ROOT / "docs/models"

_LITERAL_PATTERN = re.compile(r"Model = Literal\[(.*?)\]", re.DOTALL)

STANDARD_CAPABILITIES = frozenset(
    {"vision", "tools", "reasoning", "audio", "video", "image_generation"}
)

_ACTIVATION_MARKERS = (
    "activate",
    "activation",
    "modelnotopen",
    "not activated",
    "has not activated",
    "model_not_available",
    "dedicated endpoint",
    "non-serverless",
)

_BILLING_MARKERS = (
    "payment_required",
    "credits_exhausted",
    "credit exhausted",
    "run out of credits",
    "balance_units",
)

_NON_CHAT_MARKERS = (
    "not a chat model",
    "only supported in v1/responses",
    "v1/responses and not in v1/chat/completions",
)

_NON_TEXT_MARKERS = (
    "response modalities",
    "accepts the following combination of response modalities",
)

# Providers using non-OpenAI-chat-completions APIs — skipped in live probes.
_SKIP_LIVE_PROVIDERS = frozenset({"anthropic"})

# OpenAI models that do not accept chat/completions text probes.
_OPENAI_NON_CHAT_MODELS = frozenset(
    {
        "gpt-5.1-codex",
        "gpt-5.2-pro",
        "o3-pro",
        "o3-deep-research",
        "o4-mini-deep-research",
    }
)

_DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
}


class Status(str, Enum):
    OK = "ok"
    IN_CATALOG = "in_catalog"
    ACTIVATION_REQUIRED = "activation_required"
    DEDICATED_ONLY = "dedicated_only"
    DEAD = "dead"
    NO_KEY = "no_key"
    SKIPPED = "skipped"


@dataclass
class ModelResult:
    model_id: str
    provider: str
    api_name: str
    status: Status
    detail: str = ""


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _load_models() -> list[dict]:
    with MODELS_YAML.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("models", [])


def _offline_audit(models: list[dict]) -> list[str]:
    """Return a list of structural error messages."""
    errors: list[str] = []
    from timbal.core.llm import _PROVIDERS

    seen: set[str] = set()
    for m in models:
        mid = m["id"]
        if mid in seen:
            errors.append(f"duplicate model id: {mid}")
        seen.add(mid)

        if "/" not in mid:
            errors.append(f"model id missing provider prefix: {mid}")
            continue

        provider, _ = mid.split("/", 1)
        if m.get("provider") != provider:
            errors.append(f"provider mismatch for {mid}: yaml={m.get('provider')} id={provider}")

        if provider not in _PROVIDERS:
            errors.append(f"unknown provider '{provider}' for {mid} (not in llm registry _PROVIDERS)")

        for cap in m.get("capabilities", []):
            if cap not in STANDARD_CAPABILITIES:
                errors.append(f"non-standard capability '{cap}' on {mid}")

        if m.get("requires_activation") and not m.get("notes"):
            errors.append(f"requires_activation set but notes missing on {mid}")

        if m.get("dedicated_only") and not m.get("notes"):
            errors.append(f"dedicated_only set but notes missing on {mid}")

        if m.get("requires_activation") and m.get("dedicated_only"):
            errors.append(f"model has both requires_activation and dedicated_only: {mid}")

        errors.extend(_check_pricing_fields(m))
        errors.extend(_check_effort_fields(m))

    ids = {m["id"] for m in models}
    for m in models:
        target = m.get("routes_to")
        if target is not None and target not in ids:
            errors.append(f"routes_to on {m['id']} names a model not in the catalog: {target}")
        if target == m["id"]:
            errors.append(f"routes_to on {m['id']} names itself")

    return errors


def _check_effort_fields(m: dict) -> list[str]:
    """``reasoning_efforts`` / ``routes_to`` / ``routes_from``, which the router maps efforts from."""
    import datetime as dt

    from timbal.core.llm.effort import EFFORT_FIELDS, EFFORT_ORDER

    errors: list[str] = []
    mid = m["id"]
    for field in EFFORT_FIELDS.values():
        efforts = m.get(field)
        if efforts is None:
            continue
        if not isinstance(efforts, list) or not all(isinstance(e, str) for e in efforts):
            errors.append(f"{field} on {mid} must be a list of strings")
        else:
            unknown = [e for e in efforts if e not in EFFORT_ORDER]
            if unknown:
                errors.append(f"{field} on {mid} has unknown levels {unknown} (known: {list(EFFORT_ORDER)})")
            if efforts != [e for e in EFFORT_ORDER if e in efforts]:
                errors.append(f"{field} on {mid} must be in EFFORT_ORDER order: {efforts}")
            if "reasoning" not in (m.get("capabilities") or []):
                errors.append(f"{field} on {mid}, which lacks the reasoning capability")
    since = m.get("routes_from")
    if since is not None:
        try:
            dt.date.fromisoformat(since)
        except (TypeError, ValueError):
            errors.append(f"routes_from on {mid} must be a quoted ISO date: {since}")
    if since is not None and m.get("routes_to") is None:
        errors.append(f"routes_from on {mid} without routes_to")
    return errors


_PRICE_FIELDS = ("input_price", "output_price", "cached_input_price", "cache_write_price", "cache_write_1h_price")


def _check_pricing_fields(m: dict) -> list[str]:
    """Validate optional cache / long-context pricing so collectors and cost tables can trust it."""
    errors: list[str] = []
    mid = m["id"]

    for field in _PRICE_FIELDS:
        value = m.get(field)
        if value is not None and (not isinstance(value, (int, float)) or value < 0):
            errors.append(f"{field} must be a non-negative number on {mid}: {value!r}")

    service_tiers = m.get("service_tiers")
    if service_tiers is not None:
        if not isinstance(service_tiers, dict):
            errors.append(f"service_tiers must be a mapping on {mid}")
        else:
            unknown_tiers = set(service_tiers) - {"fast", "flex", "ultrafast"}
            if unknown_tiers:
                errors.append(f"unknown service_tiers on {mid}: {sorted(unknown_tiers)}")
            for tier, multiplier in service_tiers.items():
                if (
                    not isinstance(multiplier, (int, float))
                    or isinstance(multiplier, bool)
                    or multiplier <= 0
                ):
                    errors.append(f"service_tiers.{tier} must be a positive number on {mid}: {multiplier!r}")

    long_context = m.get("long_context")
    if long_context is None:
        return errors
    if not isinstance(long_context, dict):
        return [*errors, f"long_context must be a mapping on {mid}"]

    threshold = long_context.get("threshold")
    if not isinstance(threshold, int) or isinstance(threshold, bool) or threshold <= 0:
        errors.append(f"long_context.threshold must be a positive int on {mid}: {threshold!r}")
    context_window = m.get("context_window")
    if isinstance(threshold, int) and isinstance(context_window, int) and threshold >= context_window:
        errors.append(f"long_context.threshold ({threshold}) must be below context_window ({context_window}) on {mid}")

    for field in ("input_price", "output_price"):
        if long_context.get(field) is None:
            errors.append(f"long_context.{field} is required on {mid}")
    # Collectors split cache writes into their own unit whenever the base tier prices them,
    # and that unit carries the tier suffix over the threshold — so the long tier must price it too.
    if m.get("cache_write_price") is not None and long_context.get("cache_write_price") is None:
        errors.append(f"long_context.cache_write_price is required on {mid} because cache_write_price is set")
    if m.get("cached_input_price") is not None and long_context.get("cached_input_price") is None:
        errors.append(f"long_context.cached_input_price is required on {mid} because cached_input_price is set")
    if m.get("cache_write_1h_price") is not None and long_context.get("cache_write_1h_price") is None:
        errors.append(f"long_context.cache_write_1h_price is required on {mid} because cache_write_1h_price is set")
    for field in _PRICE_FIELDS:
        value = long_context.get(field)
        if value is not None and (not isinstance(value, (int, float)) or value < 0):
            errors.append(f"long_context.{field} must be a non-negative number on {mid}: {value!r}")
        # A long-context tier that is cheaper than the base tier is almost certainly a typo.
        base = m.get(field)
        if isinstance(value, (int, float)) and isinstance(base, (int, float)) and value < base:
            errors.append(f"long_context.{field} ({value}) is below base {field} ({base}) on {mid}")

    inclusive = long_context.get("inclusive")
    if inclusive is not None and not isinstance(inclusive, bool):
        errors.append(f"long_context.inclusive must be a bool on {mid}: {inclusive!r}")

    unknown = set(long_context) - {"threshold", "inclusive", *_PRICE_FIELDS}
    if unknown:
        errors.append(f"unknown long_context keys on {mid}: {sorted(unknown)}")

    return errors


def _literal_model_ids() -> list[str]:
    source = MODELS_PY.read_text(encoding="utf-8")
    match = _LITERAL_PATTERN.search(source)
    if not match:
        raise ValueError(f"could not find Model = Literal[...] block in {MODELS_PY}")
    return re.findall(r'"([^"]+)"', match.group(1))


def _check_models_py_sync(models: list[dict]) -> list[str]:
    """Ensure core/models.py Literal matches models.yaml (ids and order)."""
    errors: list[str] = []
    yaml_ids = [m["id"] for m in models]
    try:
        literal_ids = _literal_model_ids()
    except ValueError as exc:
        return [str(exc)]

    yaml_set = set(yaml_ids)
    literal_set = set(literal_ids)
    for mid in yaml_ids:
        if mid not in literal_set:
            errors.append(f"models.yaml id missing from core/models.py Literal: {mid}")
    for mid in literal_ids:
        if mid not in yaml_set:
            errors.append(f"core/models.py Literal id missing from models.yaml: {mid}")
    if not errors and yaml_ids != literal_ids:
        errors.append(
            "models.yaml and core/models.py have the same ids but different order — run scripts/generate_models.py"
        )
    return errors


def _check_docs_sync(models: list[dict]) -> list[str]:
    """Ensure every catalog model appears in docs/models/{provider}.mdx."""
    errors: list[str] = []
    doc_cache: dict[str, str] = {}
    for m in models:
        provider = m["provider"]
        doc_path = DOCS_MODELS_DIR / f"{provider}.mdx"
        if not doc_path.exists():
            errors.append(f"no docs file for provider {provider} (model {m['id']})")
            continue
        if provider not in doc_cache:
            doc_cache[provider] = doc_path.read_text(encoding="utf-8")
        if f"`{m['id']}`" not in doc_cache[provider]:
            rel = doc_path.relative_to(ROOT)
            errors.append(f"model id not documented in {rel}: {m['id']}")
    return errors


def _skip_probe_reason(m: dict) -> str | None:
    """Return a human reason when a generic text chat probe is inappropriate."""
    api_name = m["id"].split("/", 1)[1]
    provider = m["provider"]
    caps = set(m.get("capabilities") or [])

    if provider == "openai" and api_name in _OPENAI_NON_CHAT_MODELS:
        return "specialized OpenAI endpoint (not chat/completions)"

    if provider == "google":
        lowered = api_name.lower()
        if "tts" in lowered or "native-audio" in lowered:
            return "audio/TTS model (non-text probe)"
        if caps == {"audio"}:
            return "audio-only model (non-text probe)"

    return None


async def _fetch_catalog(client: httpx.AsyncClient, base_url: str, api_key: str) -> set[str]:
    r = await client.get(f"{base_url.rstrip('/')}/models", headers={"Authorization": f"Bearer {api_key}"})
    r.raise_for_status()
    payload = r.json()
    if isinstance(payload, list):
        return {item.get("id", item) if isinstance(item, dict) else item for item in payload}
    return {item["id"] for item in payload.get("data", [])}


def _classify_error(
    body: str,
    status_code: int,
    *,
    requires_activation: bool,
    dedicated_only: bool,
    catalog: set[str] | None,
    api_name: str,
) -> Status:
    lower = body.lower()

    if any(m in lower for m in _BILLING_MARKERS):
        return Status.SKIPPED

    if any(m in lower for m in _NON_CHAT_MARKERS):
        if catalog is not None and api_name in catalog:
            return Status.IN_CATALOG
        return Status.SKIPPED

    if any(m in lower for m in _NON_TEXT_MARKERS):
        if catalog is not None and api_name in catalog:
            return Status.IN_CATALOG
        return Status.SKIPPED

    if requires_activation and status_code in (403, 404) and any(m in lower for m in _ACTIVATION_MARKERS):
        return Status.ACTIVATION_REQUIRED

    if status_code == 400 and any(m in lower for m in ("non-serverless", "dedicated endpoint", "model_not_available")):
        return Status.DEDICATED_ONLY if dedicated_only else Status.DEAD

    if "endpoint_not_ready" in lower:
        return Status.DEDICATED_ONLY if dedicated_only else Status.SKIPPED

    if status_code == 402:
        return Status.SKIPPED

    # Account and transient failures do not establish that a model was retired.
    if status_code in (401, 403, 408, 429) or status_code >= 500:
        return Status.SKIPPED

    if status_code in (404, 410):
        if requires_activation:
            return Status.ACTIVATION_REQUIRED
        # A catalog entry already marked dedicated-only is expected to fail
        # on the serverless endpoint until a deployment is provisioned.
        if dedicated_only and status_code == 404:
            return Status.DEDICATED_ONLY
        return Status.DEAD

    if status_code == 200:
        return Status.OK

    return Status.DEAD


async def _post_json(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    payload: dict,
) -> httpx.Response:
    return await client.post(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
    )


async def _probe_chat_completions(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    api_name: str,
    *,
    use_max_completion_tokens: bool,
) -> httpx.Response:
    payload: dict = {
        "model": api_name,
        "messages": [{"role": "user", "content": "ping"}],
        "stream": False,
    }
    if use_max_completion_tokens:
        payload["max_completion_tokens"] = 3
    else:
        payload["max_tokens"] = 3
    return await _post_json(client, f"{base_url.rstrip('/')}/chat/completions", api_key, payload)


async def _probe_openai_responses(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    api_name: str,
) -> httpx.Response:
    payload = {
        "model": api_name,
        "input": "ping",
        # The Responses API enforces a minimum of 16 — 3 turned every
        # responses-only model (gpt-5.x-pro) into a false DEAD.
        "max_output_tokens": 16,
        "store": False,
    }
    return await _post_json(client, f"{base_url.rstrip('/')}/responses", api_key, payload)


async def _probe_completion(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    provider: str,
    api_name: str,
    *,
    requires_activation: bool,
    dedicated_only: bool,
    catalog: set[str] | None,
) -> tuple[Status, str]:
    # Match the llm router: prefer max_completion_tokens on chat/completions.
    r = await _probe_chat_completions(
        client, base_url, api_key, api_name, use_max_completion_tokens=True
    )
    if r.status_code == 200:
        return Status.OK, "completion ok"

    body = r.text
    lower = body.lower()

    # Legacy providers still expect max_tokens.
    if "max_completion_tokens" in lower and "unsupported" in lower:
        r = await _probe_chat_completions(
            client, base_url, api_key, api_name, use_max_completion_tokens=False
        )
        if r.status_code == 200:
            return Status.OK, "completion ok"
        body = r.text
        lower = body.lower()

    # OpenAI reasoning models reject max_tokens — retry was already completion_tokens first.
    # Responses-only models: try /v1/responses (Timbal's default OpenAI path).
    if provider == "openai" and any(m in lower for m in _NON_CHAT_MARKERS):
        r = await _probe_openai_responses(client, base_url, api_key, api_name)
        if r.status_code == 200:
            return Status.OK, "responses ok"
        body = r.text

    status = _classify_error(
        body,
        r.status_code,
        requires_activation=requires_activation,
        dedicated_only=dedicated_only,
        catalog=catalog,
        api_name=api_name,
    )
    return status, body[:240].replace("\n", " ")


def _resolve_base_url(provider: str, config) -> str | None:
    if config.default_base_url:
        return config.default_base_url
    return _DEFAULT_BASE_URLS.get(provider)


async def _audit_model(
    client: httpx.AsyncClient,
    m: dict,
    provider: str,
    base_url: str,
    api_key: str,
    catalog: set[str] | None,
) -> ModelResult:
    api_name = m["id"].split("/", 1)[1]
    requires_activation = bool(m.get("requires_activation"))
    dedicated_only = bool(m.get("dedicated_only"))

    skip_reason = _skip_probe_reason(m)
    if skip_reason:
        if catalog is not None and api_name in catalog:
            return ModelResult(m["id"], provider, api_name, Status.IN_CATALOG, f"in catalog ({skip_reason})")
        return ModelResult(m["id"], provider, api_name, Status.SKIPPED, skip_reason)

    try:
        status, detail = await _probe_completion(
            client,
            base_url,
            api_key,
            provider,
            api_name,
            requires_activation=requires_activation,
            dedicated_only=dedicated_only,
            catalog=catalog,
        )
        if status == Status.OK and catalog is not None and api_name in catalog:
            status = Status.IN_CATALOG
        return ModelResult(m["id"], provider, api_name, status, detail)
    except httpx.TimeoutException:
        return ModelResult(m["id"], provider, api_name, Status.SKIPPED, "probe timed out")
    except Exception as exc:
        return ModelResult(m["id"], provider, api_name, Status.SKIPPED, f"probe error: {exc}")


async def _live_audit(models: list[dict]) -> list[ModelResult]:
    from timbal.core.llm import _PROVIDERS

    by_provider: dict[str, list[dict]] = {}
    for m in models:
        by_provider.setdefault(m["provider"], []).append(m)

    results: list[ModelResult] = []
    sem = asyncio.Semaphore(8)

    async with httpx.AsyncClient(timeout=httpx.Timeout(90.0)) as client:

        async def _bounded(coro):
            async with sem:
                return await coro

        for provider, provider_models in sorted(by_provider.items()):
            config = _PROVIDERS.get(provider)
            if config is None:
                continue

            if provider in _SKIP_LIVE_PROVIDERS:
                for m in provider_models:
                    results.append(
                        ModelResult(
                            m["id"],
                            provider,
                            m["id"].split("/", 1)[1],
                            Status.SKIPPED,
                            "live audit skipped (non-chat-completions API)",
                        )
                    )
                continue

            api_key = os.getenv(config.env_key)
            if not api_key:
                for m in provider_models:
                    results.append(
                        ModelResult(
                            m["id"],
                            provider,
                            m["id"].split("/", 1)[1],
                            Status.NO_KEY,
                            f"{config.env_key} not set",
                        )
                    )
                continue

            base_url = _resolve_base_url(provider, config)
            if not base_url:
                for m in provider_models:
                    results.append(
                        ModelResult(
                            m["id"],
                            provider,
                            m["id"].split("/", 1)[1],
                            Status.SKIPPED,
                            "no base URL for catalog/probe audit",
                        )
                    )
                continue

            catalog: set[str] | None
            try:
                catalog = await _fetch_catalog(client, base_url, api_key)
            except Exception as exc:
                catalog = None
                for m in provider_models:
                    results.append(
                        ModelResult(
                            m["id"],
                            provider,
                            m["id"].split("/", 1)[1],
                            Status.SKIPPED,
                            f"catalog fetch failed: {exc}",
                        )
                    )
                continue

            probe_results = await asyncio.gather(
                *[
                    _bounded(_audit_model(client, m, provider, base_url, api_key, catalog))
                    for m in provider_models
                ]
            )
            results.extend(probe_results)

    return results


def _print_results(results: list[ModelResult]) -> None:
    by_status: dict[Status, list[ModelResult]] = {}
    for r in results:
        by_status.setdefault(r.status, []).append(r)

    for status in Status:
        items = by_status.get(status, [])
        if not items:
            continue
        print(f"\n{status.value.upper()} ({len(items)})")
        for r in sorted(items, key=lambda x: x.model_id):
            suffix = f" — {r.detail}" if r.detail else ""
            print(f"  {r.model_id}{suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit models.yaml")
    parser.add_argument("--offline", action="store_true", help="Structural checks only (no network)")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on DEAD models or DEDICATED_ONLY without dedicated_only flag",
    )
    args = parser.parse_args()

    if not MODELS_YAML.exists():
        print(f"error: {MODELS_YAML} not found", file=sys.stderr)
        return 1

    models = _load_models()
    if not models:
        print("error: no models in models.yaml", file=sys.stderr)
        return 1

    errors = _offline_audit(models)
    errors.extend(_check_models_py_sync(models))
    errors.extend(_check_docs_sync(models))
    if errors:
        print("OFFLINE ERRORS:")
        for err in errors:
            print(f"  ✗ {err}")
    else:
        print(f"Offline checks passed ({len(models)} models; models.py + docs in sync)")

    exit_code = 1 if errors else 0

    if args.offline:
        return exit_code

    _load_dotenv()
    try:
        results = asyncio.run(_live_audit(models))
    except Exception as exc:
        print(f"live audit failed: {exc}", file=sys.stderr)
        return 1
    _print_results(results)

    models_by_id = {m["id"]: m for m in models}
    dead: list[ModelResult] = []
    unexpected_dedicated: list[ModelResult] = []

    for r in results:
        if r.status == Status.DEAD:
            dead.append(r)
            if args.strict:
                print(f"\nerror: dead model {r.model_id}", file=sys.stderr)
        elif r.status == Status.DEDICATED_ONLY and not models_by_id[r.model_id].get("dedicated_only"):
            unexpected_dedicated.append(r)
            print(f"\nwarning: dedicated-only model listed as serverless: {r.model_id}", file=sys.stderr)
            if args.strict:
                exit_code = 1

    _print_summary(results)
    if unexpected_dedicated:
        print(f"  {len(unexpected_dedicated)} DEDICATED_ONLY without dedicated_only flag in yaml")

    if args.strict and dead:
        exit_code = 1

    return exit_code


def _print_summary(results: list[ModelResult]) -> None:
    """Keep unverified entries separate from successful probes in audit output."""
    counts = Counter(r.status for r in results)
    print(f"\nLive summary ({len(results)} models): "
          f"{counts[Status.OK]} OK, {counts[Status.IN_CATALOG]} IN_CATALOG, "
          f"{counts[Status.ACTIVATION_REQUIRED]} ACTIVATION_REQUIRED, "
          f"{counts[Status.DEDICATED_ONLY]} DEDICATED_ONLY, "
          f"{counts[Status.DEAD]} DEAD, {counts[Status.SKIPPED]} SKIPPED, {counts[Status.NO_KEY]} NO_KEY")
    if counts[Status.SKIPPED] or counts[Status.NO_KEY]:
        print("  SKIPPED and NO_KEY entries are unverified, not confirmed available.")


if __name__ == "__main__":
    sys.exit(main())
