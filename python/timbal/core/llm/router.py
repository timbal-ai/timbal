"""Model-string dispatch: fallback/TestModel short-circuits, client resolution,
file loading, and per-API request dispatch through the shared retry loop."""

from collections.abc import Iterator
from functools import cache
from io import IOBase
from typing import Any

import structlog
from pydantic import BaseModel, SecretStr

from ...state import get_call_id, get_or_create_run_context, get_run_context, set_billing_id
from ...types.message import Message
from ...utils import create_model_from_handler
from ..attachment_limit import bound_unfittable_attachments, load_attachments
from ..runnable import Runnable
from .chat_completions import prepare_chat_completions_request
from .clients import _resolve_client_async as _resolve_client
from .effort import EffortAPI, EffortChange, map_reasoning_effort, requested_effort, served_model, without_effort
from .messages import prepare_messages_request
from .prompt_cache import PROMPT_CACHE_KEY_HEADER, SystemPrompt, session_prompt_cache_key
from .registry import _PROVIDERS, TIMBAL_OPENAI_API
from .responses import prepare_responses_request
from .retry import _retry_on_error

logger = structlog.get_logger("timbal.core.llm")


def _provider_param(value: Any, key: str | None = None, snapshots: dict[int, list[Any]] | None = None) -> Any:
    """Prepare native overrides before tool filtering and retries."""
    # Raw extensions use wire aliases throughout, including inside nested lists.
    raw = key == "extra_body"
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_unset=True, by_alias=True if raw else None)
    if (key is None or raw) and isinstance(value, dict):
        return {name: _provider_param(part, key if raw else name, snapshots) for name, part in value.items()}
    if raw and isinstance(value, (tuple, list)):
        return [_provider_param(item, key) for item in value]
    # Snapshot one-shot iterators only in provider fields that accept sequences.
    # Tool filtering may also replace entries in these lists.
    if key in ("messages", "input", "system", "tools", "content", "tool_calls"):
        if isinstance(value, (list, tuple, Iterator)) and not isinstance(value, IOBase):
            # Share only the raw iterator contents within one fallback chain. Each
            # attempt still gets fresh lists for provider-specific tool filtering.
            if snapshots is not None and isinstance(value, Iterator):
                identity = id(value)
                if identity not in snapshots:
                    snapshots[identity] = list(value)
                value = snapshots[identity]
            # Keep native blocks opaque until the Messages adapter has chosen cache breakpoints.
            if key == "content":
                return list(value)
            return [_provider_param(item, snapshots=snapshots) for item in value]
    return value


def _set_model_metadata(provider: str, model_name: str, model_api: str) -> None:
    """Label only the active call; direct router calls may have no span."""
    run_context = get_run_context()
    if run_context is None:
        return
    span = run_context._trace.get(get_call_id())
    if span is not None:
        span.metadata.pop("reasoning_effort", None)  # A fallback entry starts a new attempt on this span.
        span.metadata.update(model_provider=provider, model_name=model_name, model_api=model_api)


def _note_effort_change(model: str, change: EffortChange, error: str | None = None) -> None:
    """Record on the call's span, and in the log, that the effort sent differs from the one asked for."""
    run_context = get_run_context()
    span = run_context._trace.get(get_call_id()) if run_context is not None else None
    if span is not None:
        span.metadata["reasoning_effort"] = change.as_metadata()
    if change.reason == "catalog":
        logger.info("reasoning_effort_mapped", model=model, **change.as_metadata())
    else:
        # The catalog was wrong or silent about this model: worth fixing there.
        logger.warning("reasoning_effort_rejected", model=model, error=error, **change.as_metadata())


@cache
def _llm_params_model():
    """All agents use the same router signature. Defaults and inputs stay on the individual tool."""
    return create_model_from_handler(name="LlmParams", handler=_llm_router)


async def _llm_router(
    model: Any,  # Model | str | TestModel — typed as Any so Pydantic doesn't reject TestModel instances
    system_prompt: str | SystemPrompt | None = None,
    messages: list[Message] | None = None,
    tools: list[Runnable] | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    output_model: type[BaseModel] | None = None,
    base_url: str | SecretStr | None = None,
    api_key: str | SecretStr | None = None,
    max_retries: int | None = None,
    retry_delay: float = 1.0,
    fail_fast_rate_limit: bool = False,
    provider_params: dict[str, Any] | None = None,
    stream_idle_timeout: float | None = None,
    deferred_tools: list[str] | None = None,
    *,
    _iterator_snapshots: dict[int, list[Any]] | None = None,
) -> Message:  # type: ignore[misc]  # Declared as Message for framework schema generation; runtime is an async generator of provider-specific chunks.
    """
    Internal LLM router function.

    WARNING: This function is for internal use only and may change frequently
    as LLM providers update their APIs. Use the stable Agent/Workflow APIs instead.
    """
    messages = messages or []
    provider_params = provider_params or {}

    if getattr(model, "__timbal_fallback_model__", False):
        async for chunk in model.route(
            _llm_router,
            _iterator_snapshots={},
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            output_model=output_model,
            base_url=base_url,
            api_key=api_key,
            max_retries=max_retries,
            retry_delay=retry_delay,
            provider_params=provider_params,
            stream_idle_timeout=stream_idle_timeout,
            deferred_tools=deferred_tools,
        ):
            yield chunk  # type: ignore[return-type]
        return

    # Convert SecretStr to str if needed
    if isinstance(base_url, SecretStr):
        base_url = base_url.get_secret_value()
    if isinstance(api_key, SecretStr):
        api_key = api_key.get_secret_value()

    # TestModel short-circuit — delegates to model.stream() with no network call.
    if hasattr(model, "stream"):
        _set_model_metadata(getattr(model, "provider", "test"), getattr(model, "model_name", "model"), "in_process")
        async for chunk in model.stream(messages=messages, output_model=output_model):
            yield chunk  # type: ignore[return-type]
        return

    if "/" not in model:
        raise ValueError("Model must be in format 'provider/model_name'")

    set_billing_id(model)
    provider, model_name = model.split("/", 1)
    api: EffortAPI = (
        "responses" if provider in ("openai", "xai") and TIMBAL_OPENAI_API == "responses" else "chat_completions"
    )
    # Fallbacks re-enter here. Keep the actual request API even if a proxy relabels the serving model.
    _set_model_metadata(provider, model_name, "messages" if provider == "anthropic" else api)

    config = _PROVIDERS.get(provider)
    if config is None:
        raise ValueError(f"Unsupported provider: {provider}")

    # Validate effort before I/O without consuming unrelated one-shot overrides.
    if provider_params and isinstance(reasoning := provider_params.get("reasoning"), BaseModel):
        provider_params = {**provider_params, "reasoning": _provider_param(reasoning)}

    # model_params outlive the model they were written for (a Studio publish, a
    # per-call override, a provider reroute): send the effort this model takes.
    asked = requested_effort(provider_params)
    if provider != "anthropic":
        provider_params, effort_change = map_reasoning_effort(model, provider_params, api=api)
        if effort_change is not None:
            _note_effort_change(model, effort_change)

    # Anthropic requires max_tokens
    if provider == "anthropic" and not max_tokens:
        raise ValueError("'max_tokens' is required for claude models.")

    run_context = get_or_create_run_context()
    call_id = get_call_id()
    # Per-request headers: change every call, so passed via extra_headers on each .create().
    request_headers: dict[str, str] = {
        "x-timbal-run-id": run_context.id,
    }
    if call_id:
        request_headers["x-timbal-call-id"] = call_id
    # Stable per-session key. OpenAI also gets it as prompt_cache_key on the
    # body; the header is what the platform proxy forwards for every provider.
    cache_key = session_prompt_cache_key(provider_params)
    if cache_key:
        request_headers[PROMPT_CACHE_KEY_HEADER] = cache_key
    if run_context.platform_config and run_context.platform_config.subject:
        if run_context.platform_config.subject.app_id:
            request_headers["x-timbal-app-id"] = run_context.platform_config.subject.app_id
        if run_context.platform_config.subject.project_id:
            request_headers["x-timbal-project-id"] = run_context.platform_config.subject.project_id

    client, base_url = await _resolve_client(provider, config, api_key, base_url, run_context)

    messages = await load_attachments(messages)
    # Bound attachments estimated to exceed this model's window, so a huge upload in
    # memory does not keep overflowing later requests.
    messages = bound_unfittable_attachments(messages, model)

    # Leave one-shot overrides untouched if validation, client setup or file loading fails.
    if provider_params:
        provider_params = _provider_param(provider_params, snapshots=_iterator_snapshots)

    # Per-API request builders return the stream factory; the single retry
    # loop below is shared, so the per-chunk generator nesting is identical
    # to an inline implementation.
    request_kwargs: dict[str, Any] = {
        "client": client,
        "model_name": model_name,
        "request_headers": request_headers,
        "system_prompt": system_prompt,
        "messages": messages,
        "tools": tools,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "output_model": output_model,
    }

    # Retry a refused effort once without it. Keep dispatch in this frame so
    # each suspended stream need not retain two closures and their cells.
    fallback = without_effort(provider_params) if provider != "anthropic" else None
    emitted = False
    while True:
        try:
            if provider == "anthropic":
                create_stream, context = prepare_messages_request(
                    **request_kwargs, provider_params=provider_params, deferred_tools=deferred_tools
                )
            elif api == "responses":
                create_stream, context = prepare_responses_request(
                    provider=provider,
                    **request_kwargs,
                    provider_params=provider_params,
                    deferred_tools=deferred_tools,
                )
            else:
                create_stream, context = prepare_chat_completions_request(
                    provider=provider, config=config, **request_kwargs, provider_params=provider_params
                )

            async for res_chunk in _retry_on_error(
                create_stream,
                max_retries,
                retry_delay,
                context,
                fail_fast_rate_limit=fail_fast_rate_limit,
                idle_timeout=stream_idle_timeout,
            ):
                emitted = True
                yield res_chunk  # type: ignore[return-type]
            return
        except Exception as e:
            if emitted or fallback is None or asked is None or getattr(e, "status_code", None) != 400:
                raise
            _note_effort_change(
                model,
                EffortChange(asked=asked, sent=None, served_by=served_model(model), reason="provider_rejected"),
                error=str(e),
            )
            provider_params, fallback = fallback, None
