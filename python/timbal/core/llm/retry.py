"""Retry loop for transient provider failures (rate limits, timeouts, 5xx)."""

import asyncio
import contextlib
import random

import structlog

from ...errors import ModelStreamStalled
from ..provider_errors import provider_error_classes, retryable_http_status
from .effort import add_provider_detail

logger = structlog.get_logger("timbal.core.llm")

MAX_RETRY_DELAY = 30.0


def _stream_factory(create, headers, params):
    """Open a fresh stream per attempt and close it even when the consumer stops early."""

    async def stream():
        response = await create(extra_headers=headers, **params)
        try:
            async for chunk in response:
                yield chunk
        finally:
            if hasattr(response, "aclose"):
                await response.aclose()

    return stream


class _IdleWatchdog:
    """Apply the idle timeout only while waiting for the next provider chunk."""

    def __init__(self, timeout: float | None):
        self.timeout = timeout
        self._loop = asyncio.get_running_loop()
        self._timer: asyncio.TimerHandle | None = None
        self._reading: asyncio.Timeout | None = None

    def _arm_deadline(self) -> None:
        self._timer = None
        if self._reading is not None:
            self._reading.reschedule(self._deadline)

    async def read(self, stream, *, after_output: bool):
        if self.timeout is None:
            return await stream.__anext__()
        # Share a single early wakeup across fast chunks. At that point arm
        # asyncio's timeout for the current read's exact deadline. During
        # a yield there is no active scope and no consumer to cancel.
        self._deadline = self._loop.time() + self.timeout
        if self.timeout > 0 and self._timer is None:
            self._timer = self._loop.call_later(self.timeout / 2, self._arm_deadline)
        try:
            async with asyncio.timeout(None if self._timer is not None else self.timeout) as self._reading:
                return await stream.__anext__()
        except TimeoutError as e:
            raise ModelStreamStalled(self.timeout, after_output=after_output) from e
        finally:
            self._reading = None

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()


async def _retry_on_error(
    async_gen_func,
    max_retries: int | None,
    retry_delay: float,
    context: str,
    fail_fast_rate_limit: bool = False,
    idle_timeout: float | None = None,
):
    """Helper to retry an async generator function on transient failures.

    Retry empty streams, connection failures, timeouts, rate limits, conflicts
    and server errors before the first event. HTTP responses may override the
    default status policy with x-should-retry. After output, never replay a
    request even if a transport raises a normally retryable exception.

    Retry delays honor a ``Retry-After`` response header as a floor, but are
    always capped at ``MAX_RETRY_DELAY`` — a provider-side cooldown of minutes
    must never turn into an in-place sleep of minutes.

    Args:
        async_gen_func: Async callable that returns an async generator
        max_retries: Explicit retry budget, including empty streams and stalls
            before output. When omitted, retry transient provider errors twice.
        retry_delay: Base delay for exponential backoff
        context: Description for logging (e.g., "Anthropic API")
        fail_fast_rate_limit: If True, rate-limit errors (RateLimitError / 429)
            are raised immediately instead of retried in place. Set by
            FallbackModel for every entry that still has a fallback behind it:
            a rate-limited provider is unavailable for a while by definition,
            so the chain should move on rather than sleep.
        idle_timeout: Seconds the stream may stay silent between chunks
            (``None``: forever). A stall before the first chunk is retried
            like a timeout; one after it raises ``ModelStreamStalled``.

    Yields:
        Items from the async generator

    Raises:
        Exception: Original exception if not retryable or max retries exceeded
    """
    # The SDKs retried transient requests twice. Empty streams and Timbal's
    # idle watchdog have always required an explicit budget to replay a call.
    retry_empty_or_stalled = max_retries is not None
    if max_retries is None:
        max_retries = 2

    for attempt in range(max_retries + 1):
        async_gen = None
        watchdog = _IdleWatchdog(idle_timeout)
        started = False
        try:
            async_gen = async_gen_func()
            # Try to get the first item to detect empty streams
            first_item = await watchdog.read(async_gen, after_output=False)
            # Success - yield first item and then all remaining items
            started = True
            yield first_item
            while True:
                try:
                    item = await watchdog.read(async_gen, after_output=True)
                except StopAsyncIteration:
                    break
                yield item
            return  # Successfully completed

        except StopAsyncIteration as e:
            if not retry_empty_or_stalled:
                raise RuntimeError("Empty provider stream") from e
            last_error = e
            error_type = "empty_stream"
            error_msg = "Empty stream"

        except ModelStreamStalled as e:
            # The abandoned stream still holds its connection.
            with contextlib.suppress(Exception):
                await async_gen.aclose()
            if e.after_output:
                logger.error("Model stream stalled after output", context=context, idle_timeout=idle_timeout)
                raise
            if not retry_empty_or_stalled:
                raise
            last_error = e
            error_type = "stream_stalled"
            error_msg = str(e)

        except Exception as e:
            if started:
                raise
            last_error = e
            error_type = type(e).__name__
            error_msg = str(e)

            is_retryable = False
            err_cls = provider_error_classes()

            if isinstance(e, err_cls["rate_limit"]):
                is_retryable = retryable_http_status(e, rate_limited=True)
                error_type = "rate_limit"

            elif isinstance(e, err_cls["timeout"]):
                is_retryable = True
                error_type = "timeout"

            elif isinstance(e, err_cls["connection"]):
                is_retryable = True
                error_type = "connection_error"

            elif isinstance(e, err_cls["status"]):
                is_retryable = retryable_http_status(e)
                status_code = getattr(e, "status_code", None)
                if status_code == 429:
                    error_type = "rate_limit"
                elif status_code == 503:
                    error_type = "service_unavailable"
                else:
                    error_type = f"http_error_{status_code}"

            # If not retryable, re-raise immediately, with the provider's own
            # explanation when the SDK left it out of the message.
            if not is_retryable:
                add_provider_detail(e)
                error_msg = str(e)
                logger.error(
                    "Non-retryable error from LLM provider", context=context, error_type=error_type, error=error_msg
                )
                raise

            if fail_fast_rate_limit and error_type == "rate_limit":
                add_provider_detail(e)
                logger.warning(
                    "Rate limited and a fallback model is configured, failing over without retrying",
                    context=context,
                    error=error_msg,
                )
                raise

        finally:
            watchdog.close()

        # Retry logic for retryable errors
        if attempt < max_retries:
            cap = min(retry_delay * (2**attempt), MAX_RETRY_DELAY)
            delay = random.uniform(0, cap)
            retry_after = _retry_after_seconds(last_error)
            if retry_after is not None:
                delay = min(max(delay, retry_after), MAX_RETRY_DELAY)
            logger.warning(
                "Retryable error from LLM provider, retrying...",
                context=context,
                error_type=error_type,
                error=error_msg,
                attempt=attempt + 1,
                max_retries=max_retries,
                delay=delay,
            )
            await asyncio.sleep(delay)
        else:
            # Max retries exceeded
            logger.error(
                "Max retries exceeded for LLM provider", context=context, error_type=error_type, max_retries=max_retries
            )
            add_provider_detail(last_error)
            raise last_error


def _retry_after_seconds(exc: BaseException | None) -> float | None:
    if exc is None:
        return None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    for header, divisor in (("retry-after-ms", 1000), ("Retry-After", 1)):
        value = headers.get(header)
        if not isinstance(value, str):
            continue
        try:
            delay = float(value) / divisor
        except ValueError:
            if header != "Retry-After":
                continue
            from email.utils import parsedate_to_datetime
            from time import time

            try:
                delay = parsedate_to_datetime(value).timestamp() - time()
            except (TypeError, ValueError, OverflowError, OSError):
                return None
        if delay >= 0:
            return delay
    return None
