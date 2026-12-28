"""The reasoning effort a model accepts, mapped before the request is sent.

``model_params`` are written for one model and outlive it: a Studio publish
changes ``model``, a voice session overrides it per call, a provider reroutes a
retired id to a newer model. An effort that model doesn't take (``none`` on
Gemini 3.5 Flash-Lite) then fails every call with a 400.

``models.yaml`` records the efforts accepted by each API (probed by
``scripts/probe_reasoning_efforts.py``) and announced
reroutes (``routes_to``, effective from ``routes_from``). A requested effort
outside that list is sent as the nearest one the model takes; an empty list
means the model takes none and the parameter is left out. A model without a
list is unknown and its request is sent as written.

What the catalog can't know (a reroute nobody announced, a model outside it) is
caught after the fact: see :func:`without_effort` and the router.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Any, Literal

from ..models import _catalog_entry

#: Effort spellings, lowest to highest. Providers accept different subsets.
EFFORT_ORDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

EffortAPI = Literal["chat_completions", "responses", "messages"]
EFFORT_FIELDS: dict[EffortAPI, str] = {
    "chat_completions": "reasoning_efforts",
    "responses": "responses_reasoning_efforts",
    # Claude has one API of its own: its models' list is the first one.
    "messages": "reasoning_efforts",
}

#: A reroute chain longer than this is a catalog loop, not a reroute.
_MAX_REROUTES = 3


@dataclass(frozen=True)
class EffortChange:
    """What the request asked for and what it was sent with, for the trace."""

    asked: str
    #: ``None`` when the parameter was left out.
    sent: str | None
    #: The model whose catalog entry decided (the reroute target, if any).
    served_by: str
    #: ``catalog`` (mapped before sending) or ``provider_rejected`` (the retry).
    reason: str = "catalog"

    def as_metadata(self) -> dict[str, Any]:
        return {"asked": self.asked, "sent": self.sent, "served_by": self.served_by, "reason": self.reason}


def _today() -> _dt.date:
    return _dt.datetime.now(_dt.UTC).date()


def served_model(model_id: str, today: _dt.date | None = None) -> str:
    """The model a request for ``model_id`` is served by, following announced reroutes in effect."""
    today = today or _today()
    current = model_id
    for _ in range(_MAX_REROUTES):
        entry = _catalog_entry(current) or {}
        target, since = entry.get("routes_to"), entry.get("routes_from")
        if not target:
            return current
        if since is not None:
            start = since if isinstance(since, _dt.date) else _dt.date.fromisoformat(str(since))
            if today < start:
                return current
        current = target
    return current


def accepted_efforts(
    model_id: str, today: _dt.date | None = None, *, api: EffortAPI = "chat_completions"
) -> tuple[str, ...] | None:
    """Efforts the serving model accepts, or ``None`` when the catalog doesn't know."""
    served = served_model(model_id, today)
    entry = _catalog_entry(served)
    field = EFFORT_FIELDS[api]
    if entry is None or field not in entry:
        return None
    return tuple(str(e) for e in entry.get(field) or ())


def nearest_effort(asked: str, accepted: tuple[str, ...]) -> str | None:
    """``asked`` if accepted, else the closest accepted level (ties go lower: faster, cheaper).

    ``None`` when the model takes no effort at all. A spelling outside
    :data:`EFFORT_ORDER` is the provider's to judge and is returned unchanged.
    """
    if asked in accepted:
        return asked
    if not accepted:
        return None
    if asked not in EFFORT_ORDER:
        return asked
    known = [e for e in accepted if e in EFFORT_ORDER]
    if not known:
        return asked
    rank = EFFORT_ORDER.index(asked)
    return min(known, key=lambda e: (abs(EFFORT_ORDER.index(e) - rank), EFFORT_ORDER.index(e)))


def normalize_responses_params(provider_params: dict[str, Any]) -> dict[str, Any]:
    """Translate the Chat Completions effort alias without losing user intent.

    Agent model switches can retain this spelling. Responses uses a nested
    object; sending the alias directly fails in the SDK before an HTTP request.
    Conflicting spellings are a configuration error, never a silent override.
    Effort values remain provider/model-owned, including future additions.
    """
    params = dict(provider_params)
    if "reasoning_effort" not in params:
        return params
    effort = params.pop("reasoning_effort")
    if effort is None:
        return params
    if not isinstance(effort, str) or not effort.strip():
        raise ValueError("model_params.reasoning_effort must be a nonempty string")
    reasoning = params.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ValueError("model_params.reasoning must be an object when reasoning_effort is supplied")
    reasoning = dict(reasoning or {})
    if reasoning.get("effort") is not None and reasoning["effort"] != effort:
        raise ValueError("Conflicting model_params.reasoning.effort and model_params.reasoning_effort")
    reasoning["effort"] = effort
    params["reasoning"] = reasoning
    return params


# Chat Completions uses a flat field. Responses and Messages use different objects.
_NESTED_IN = {"responses": "reasoning", "messages": "output_config"}
_EFFORT_KEYS = {"reasoning_effort", *_NESTED_IN.values()}


def requested_effort(provider_params: dict[str, Any]) -> str | None:
    """Read an effort in any of the three SDK spellings."""
    effort = provider_params.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip():
        return effort
    for name in _NESTED_IN.values():
        options = provider_params.get(name)
        if isinstance(options, dict):
            effort = options.get("effort")
            if isinstance(effort, str) and effort.strip():
                return effort
    return None


def _strip_effort(fields: dict[str, Any]) -> dict[str, Any]:
    """Copy the request without effort, preserving sibling options in both layers."""
    params = fields.copy()
    extra = params.get("extra_body")
    if isinstance(extra, dict):
        params["extra_body"] = extra.copy()
    for layer in (params, params.get("extra_body")):
        if not isinstance(layer, dict):
            continue
        layer.pop("reasoning_effort", None)
        for name in _NESTED_IN.values():
            options = layer.get(name)
            if isinstance(options, dict) and "effort" in options:
                remaining = layer.pop(name).copy()
                del remaining["effort"]
                if remaining:
                    layer[name] = remaining
    return params


def set_effort(provider_params: dict[str, Any], effort: str | None, *, api: EffortAPI) -> dict[str, Any]:
    """Write one effort in the destination SDK's spelling, or omit it altogether."""
    params = _strip_effort(provider_params)
    name = _NESTED_IN.get(api)
    for other in _NESTED_IN.values():
        if other != name:
            params.pop(other, None)

    if name is None:
        if effort is not None:
            params["reasoning_effort"] = effort
        return params

    # The SDK merges extra_body last and replaces whole objects. Combine the
    # destination's options here so that neither layer can hide the run's effort.
    extra = params.get("extra_body") or {}
    options = {**(params.get(name) or {}), **(extra.pop(name, None) or {})}
    if effort is not None:
        options["effort"] = effort
    if options:
        params[name] = options
    return params


def map_reasoning_effort(
    model_id: str,
    provider_params: dict[str, Any],
    today: _dt.date | None = None,
    *,
    api: EffortAPI = "chat_completions",
    override: str | None = None,
) -> tuple[dict[str, Any], EffortChange | None]:
    """Resolve the run or saved effort before writing the serving API's request."""
    if (
        override is None
        and "reasoning_effort" in provider_params
        and (api == "responses" or "reasoning" in provider_params)
    ):
        # A run override supersedes even conflicting saved aliases.
        provider_params = normalize_responses_params(provider_params)
    asked = requested_effort(provider_params) if override is None else override
    if asked is None:
        return provider_params, None

    accepted = accepted_efforts(model_id, today, api=api)
    sent = nearest_effort(asked, accepted) if accepted is not None else asked
    if sent == asked and override is None:
        # A saved setting already native to this API needs no rewrite.
        native = _NESTED_IN.get(api, "reasoning_effort")
        if _EFFORT_KEYS.intersection(provider_params) == {native}:
            return provider_params, None
    change = None if sent == asked else EffortChange(asked=asked, sent=sent, served_by=served_model(model_id, today))
    return set_effort(provider_params, sent, api=api), change


def without_effort(provider_params: dict[str, Any]) -> dict[str, Any] | None:
    """Prepare a retry only if the request named an effort."""
    return _strip_effort(provider_params) if requested_effort(provider_params) is not None else None


def provider_error_detail(error: BaseException) -> str | None:
    """The provider's own message from an SDK status error's body, when it has one.

    Newer OpenAI SDKs raise ``Error code: 400`` for a streamed request and keep
    the explanation (Gemini sends ``[{"error": {"message": ...}}]``) only in
    ``body``.
    """
    body = getattr(error, "body", None)
    if isinstance(body, list) and body:
        body = body[0]
    if not isinstance(body, dict):
        return None
    inner = body.get("error", body)
    if isinstance(inner, dict):
        message = inner.get("message")
        return str(message) if message else None
    return str(inner) if inner else None


def add_provider_detail(error: BaseException) -> None:
    """Put the provider's message into ``error`` when its text lacks it. Never raises."""
    try:
        detail = provider_error_detail(error)
        text = str(error)
        if not detail or detail in text:
            return
        enriched = f"{text} - {detail}"
        error.args = (enriched, *error.args[1:])
        if hasattr(error, "message"):
            error.message = enriched  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - an error path must not grow a new error
        return
