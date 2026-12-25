"""Tests for LLM router retry logic."""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from anthropic import (
    APIStatusError as AnthropicAPIStatusError,
)
from anthropic import (
    APITimeoutError as AnthropicAPITimeoutError,
)
from openai import (
    APIConnectionError as OpenAIAPIConnectionError,
)
from openai import (
    APIStatusError as OpenAIAPIStatusError,
)
from openai import (
    RateLimitError as OpenAIRateLimitError,
)
from timbal.core.llm import _retry_on_error


class TestRetryOnError:
    """Test the _retry_on_error helper function."""

    @pytest.mark.asyncio
    async def test_empty_stream_retries(self):
        """Test that empty streams are retried."""
        attempt_count = 0

        async def empty_stream():
            nonlocal attempt_count
            attempt_count += 1
            # Empty async generator - never yields
            return
            yield  # Make it a generator but never yield

        # In Python 3.7+, StopAsyncIteration raised from async generator becomes RuntimeError
        with pytest.raises((StopAsyncIteration, RuntimeError)):
            async for _ in _retry_on_error(empty_stream, max_retries=2, retry_delay=0.01, context="Test"):
                pass

        # Should have tried 3 times (initial + 2 retries)
        assert attempt_count == 3

    @pytest.mark.asyncio
    async def test_successful_stream_no_retry(self):
        """Test that successful streams don't retry."""
        attempt_count = 0

        async def successful_stream():
            nonlocal attempt_count
            attempt_count += 1
            yield "chunk1"
            yield "chunk2"

        chunks = []
        async for chunk in _retry_on_error(successful_stream, max_retries=2, retry_delay=0.01, context="Test"):
            chunks.append(chunk)

        assert chunks == ["chunk1", "chunk2"]
        assert attempt_count == 1  # No retries needed

    @pytest.mark.asyncio
    async def test_rate_limit_error_retries(self):
        """Test that rate limit errors are retried."""
        attempt_count = 0

        async def rate_limited_stream():
            nonlocal attempt_count
            attempt_count += 1

            if attempt_count < 3:
                # Fail first 2 attempts with rate limit
                raise OpenAIRateLimitError("Rate limit exceeded", response=MagicMock(), body=None)

            # Succeed on 3rd attempt
            yield "success"

        chunks = []
        async for chunk in _retry_on_error(rate_limited_stream, max_retries=3, retry_delay=0.01, context="Test"):
            chunks.append(chunk)

        assert chunks == ["success"]
        assert attempt_count == 3

    @pytest.mark.asyncio
    async def test_timeout_error_retries(self):
        """Test that timeout errors are retried."""
        attempt_count = 0

        async def timeout_stream():
            nonlocal attempt_count
            attempt_count += 1

            if attempt_count < 2:
                raise AnthropicAPITimeoutError(request=MagicMock())

            yield "success"

        chunks = []
        async for chunk in _retry_on_error(timeout_stream, max_retries=2, retry_delay=0.01, context="Test"):
            chunks.append(chunk)

        assert chunks == ["success"]
        assert attempt_count == 2

    @pytest.mark.asyncio
    async def test_connection_error_retries(self):
        """Test that connection errors are retried."""
        attempt_count = 0

        async def connection_error_stream():
            nonlocal attempt_count
            attempt_count += 1

            if attempt_count < 2:
                raise OpenAIAPIConnectionError(request=MagicMock())

            yield "success"

        chunks = []
        async for chunk in _retry_on_error(connection_error_stream, max_retries=2, retry_delay=0.01, context="Test"):
            chunks.append(chunk)

        assert chunks == ["success"]
        assert attempt_count == 2

    @pytest.mark.asyncio
    async def test_server_error_503_retries(self):
        """Test that 503 server errors are retried."""
        attempt_count = 0

        async def server_error_stream():
            nonlocal attempt_count
            attempt_count += 1

            if attempt_count < 2:
                response = MagicMock()
                response.status_code = 503
                raise AnthropicAPIStatusError(message="Service unavailable", response=response, body=None)

            yield "success"

        chunks = []
        async for chunk in _retry_on_error(server_error_stream, max_retries=2, retry_delay=0.01, context="Test"):
            chunks.append(chunk)

        assert chunks == ["success"]
        assert attempt_count == 2

    @pytest.mark.asyncio
    async def test_server_error_500_retries(self):
        """Test that 500 server errors are retried."""
        attempt_count = 0

        async def server_error_stream():
            nonlocal attempt_count
            attempt_count += 1

            if attempt_count < 2:
                response = MagicMock()
                response.status_code = 500
                raise OpenAIAPIStatusError(message="Internal server error", response=response, body=None)

            yield "success"

        chunks = []
        async for chunk in _retry_on_error(server_error_stream, max_retries=2, retry_delay=0.01, context="Test"):
            chunks.append(chunk)

        assert chunks == ["success"]
        assert attempt_count == 2

    @pytest.mark.asyncio
    async def test_client_error_400_no_retry(self):
        """Test that 400 client errors are NOT retried."""
        attempt_count = 0

        async def client_error_stream():
            nonlocal attempt_count
            attempt_count += 1

            response = MagicMock()
            response.status_code = 400
            raise OpenAIAPIStatusError(message="Bad request", response=response, body=None)
            yield  # Make it a generator

        with pytest.raises(OpenAIAPIStatusError):
            async for _ in _retry_on_error(client_error_stream, max_retries=2, retry_delay=0.01, context="Test"):
                pass

        # Should fail immediately, no retries
        assert attempt_count == 1

    @pytest.mark.asyncio
    async def test_auth_error_401_no_retry(self):
        """Test that 401 auth errors are NOT retried."""
        attempt_count = 0

        async def auth_error_stream():
            nonlocal attempt_count
            attempt_count += 1

            response = MagicMock()
            response.status_code = 401
            raise AnthropicAPIStatusError(message="Unauthorized", response=response, body=None)
            yield  # Make it a generator

        with pytest.raises(AnthropicAPIStatusError):
            async for _ in _retry_on_error(auth_error_stream, max_retries=2, retry_delay=0.01, context="Test"):
                pass

        # Should fail immediately, no retries
        assert attempt_count == 1

    @pytest.mark.asyncio
    async def test_max_retries_exceeded(self):
        """Test that max retries is respected."""
        attempt_count = 0

        async def always_fails_stream():
            nonlocal attempt_count
            attempt_count += 1
            raise OpenAIRateLimitError("Rate limit exceeded", response=MagicMock(), body=None)
            yield  # Make it a generator

        with pytest.raises(OpenAIRateLimitError):
            async for _ in _retry_on_error(always_fails_stream, max_retries=2, retry_delay=0.01, context="Test"):
                pass

        # Should try 3 times (initial + 2 retries)
        assert attempt_count == 3

    @pytest.mark.asyncio
    async def test_exponential_backoff(self):
        """Test that capped exponential backoff is passed to jitter."""
        delays = []

        # Patch asyncio.sleep to capture delays
        original_sleep = asyncio.sleep

        async def mock_sleep(delay):
            delays.append(delay)
            await original_sleep(0.001)  # Actually sleep a tiny bit

        with patch("asyncio.sleep", side_effect=mock_sleep):
            with patch("timbal.core.llm.retry.random.uniform", side_effect=lambda _min, cap: cap) as mock_jitter:
                with pytest.raises(OpenAIRateLimitError):
                    async for _ in _retry_on_error(always_fails_stream, max_retries=3, retry_delay=1.0, context="Test"):
                        pass

        assert mock_jitter.call_args_list[0].args == (0, 1.0)
        assert mock_jitter.call_args_list[1].args == (0, 2.0)
        assert mock_jitter.call_args_list[2].args == (0, 4.0)
        assert delays == [1.0, 2.0, 4.0]

    @pytest.mark.asyncio
    async def test_retry_after_header_is_delay_floor(self):
        """Test that Retry-After overrides shorter jitter delays."""
        response = MagicMock()
        response.headers = {"Retry-After": "2.5"}
        delays = []

        async def rate_limited_stream():
            raise OpenAIRateLimitError("Rate limit exceeded", response=response, body=None)
            yield

        async def mock_sleep(delay):
            delays.append(delay)

        with patch("asyncio.sleep", side_effect=mock_sleep):
            with patch("timbal.core.llm.retry.random.uniform", return_value=0.25):
                with pytest.raises(OpenAIRateLimitError):
                    async for _ in _retry_on_error(rate_limited_stream, max_retries=1, retry_delay=1.0, context="Test"):
                        pass

        assert delays == [2.5]

    @pytest.mark.asyncio
    async def test_retry_after_capped_at_max_delay(self):
        """A huge Retry-After must not turn into a multi-minute in-place sleep."""
        from timbal.core.llm.retry import MAX_RETRY_DELAY

        response = MagicMock()
        response.headers = {"Retry-After": "999"}
        delays = []

        async def rate_limited_stream():
            raise OpenAIRateLimitError("Rate limit exceeded", response=response, body=None)
            yield

        async def mock_sleep(delay):
            delays.append(delay)

        with patch("asyncio.sleep", side_effect=mock_sleep):
            with patch("timbal.core.llm.retry.random.uniform", return_value=0.25):
                with pytest.raises(OpenAIRateLimitError):
                    async for _ in _retry_on_error(rate_limited_stream, max_retries=1, retry_delay=1.0, context="Test"):
                        pass

        assert delays == [MAX_RETRY_DELAY]

    @pytest.mark.asyncio
    async def test_fail_fast_rate_limit_raises_without_retry(self):
        """With fail_fast_rate_limit, rate limits raise immediately — no sleep, no retry."""
        attempt_count = 0
        response = MagicMock()
        response.headers = {"Retry-After": "999"}
        delays = []

        async def rate_limited_stream():
            nonlocal attempt_count
            attempt_count += 1
            raise OpenAIRateLimitError("Rate limit exceeded", response=response, body=None)
            yield

        async def mock_sleep(delay):
            delays.append(delay)

        with patch("asyncio.sleep", side_effect=mock_sleep):
            with pytest.raises(OpenAIRateLimitError):
                async for _ in _retry_on_error(
                    rate_limited_stream, max_retries=3, retry_delay=1.0, context="Test", fail_fast_rate_limit=True
                ):
                    pass

        assert attempt_count == 1
        assert delays == []

    @pytest.mark.asyncio
    async def test_fail_fast_rate_limit_applies_to_429_status(self):
        """429 APIStatusError (not just RateLimitError) also fails fast."""
        attempt_count = 0
        response = MagicMock()
        response.status_code = 429
        response.headers = {}

        async def rate_limited_stream():
            nonlocal attempt_count
            attempt_count += 1
            raise OpenAIAPIStatusError("Too many requests", response=response, body={"message": "Daily limit reached"})
            yield

        with pytest.raises(OpenAIAPIStatusError, match="Daily limit reached"):
            async for _ in _retry_on_error(
                rate_limited_stream, max_retries=3, retry_delay=0.01, context="Test", fail_fast_rate_limit=True
            ):
                pass

        assert attempt_count == 1

    @pytest.mark.asyncio
    async def test_fail_fast_rate_limit_still_retries_server_errors(self):
        """fail_fast_rate_limit only affects rate limits — 5xx still retries in place."""
        attempt_count = 0
        response = MagicMock()
        response.status_code = 503
        response.headers = {}

        async def flaky_stream():
            nonlocal attempt_count
            attempt_count += 1
            if attempt_count < 2:
                raise OpenAIAPIStatusError("Service unavailable", response=response, body=None)
            yield "success"

        chunks = []
        async for chunk in _retry_on_error(
            flaky_stream, max_retries=2, retry_delay=0.01, context="Test", fail_fast_rate_limit=True
        ):
            chunks.append(chunk)

        assert chunks == ["success"]
        assert attempt_count == 2

    @pytest.mark.asyncio
    async def test_invalid_retry_after_uses_jitter_delay(self):
        """Test that malformed Retry-After headers are ignored."""
        response = MagicMock()
        response.headers = {"Retry-After": "nope"}
        delays = []

        async def rate_limited_stream():
            raise OpenAIRateLimitError("Rate limit exceeded", response=response, body=None)
            yield

        async def mock_sleep(delay):
            delays.append(delay)

        with patch("asyncio.sleep", side_effect=mock_sleep):
            with patch("timbal.core.llm.retry.random.uniform", return_value=0.25):
                with pytest.raises(OpenAIRateLimitError):
                    async for _ in _retry_on_error(rate_limited_stream, max_retries=1, retry_delay=1.0, context="Test"):
                        pass

        assert delays == [0.25]

    @pytest.mark.asyncio
    async def test_first_chunk_then_error(self):
        """Test that errors after first chunk are not retried."""
        attempt_count = 0

        async def partial_stream():
            nonlocal attempt_count
            attempt_count += 1

            yield "chunk1"
            # Error after first chunk
            raise RuntimeError("Something went wrong mid-stream")

        chunks = []
        with pytest.raises(RuntimeError):
            async for chunk in _retry_on_error(partial_stream, max_retries=2, retry_delay=0.01, context="Test"):
                chunks.append(chunk)

        # Should have gotten first chunk
        assert chunks == ["chunk1"]
        # Should not retry (error happened after stream started)
        assert attempt_count == 1


# Helper for exponential backoff test
async def always_fails_stream():
    raise OpenAIRateLimitError("Rate limit exceeded", response=MagicMock(), body=None)
    yield  # Make it a generator
