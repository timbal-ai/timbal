"""Opt-in proxy tests. Set TIMBAL_API_HOST, TIMBAL_ORG_ID and TIMBAL_API_KEY
in .env.test_llm_platform_proxy next to this file.
"""

from pathlib import Path

import pytest
from dotenv import dotenv_values
from timbal import Agent
from timbal.core.llm.registry import _PROVIDERS
from timbal.state import RunContext, get_run_context, set_run_context
from timbal.state.config import PlatformConfig
from timbal.state.tracing.providers import InMemoryTracingProvider

TEST_ENV_FILE = Path(__file__).with_name(".env.test_llm_platform_proxy")


@pytest.mark.integration
@pytest.mark.skipif(not TEST_ENV_FILE.is_file(), reason="Missing .env.test_llm_platform_proxy")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "openai/gpt-4o-mini",
        "anthropic/claude-haiku-4-5",
        "google/gemini-2.5-flash-lite",
        "togetherai/deepseek-ai/DeepSeek-V3.1",
    ],
)
async def test_model_uses_proxy(model, monkeypatch):
    # A developer's direct provider key would take precedence over the proxy.
    provider = model.split("/", 1)[0]
    monkeypatch.delenv(_PROVIDERS[provider].env_key, raising=False)
    env = dotenv_values(TEST_ENV_FILE)
    token = env.get("TIMBAL_API_KEY") or env.get("TIMBAL_API_TOKEN")
    config = PlatformConfig.model_validate(
        {
            "host": env["TIMBAL_API_HOST"],
            "auth": {"type": "bearer", "token": token},
            "subject": {"org_id": env["TIMBAL_ORG_ID"]},
        }
    )
    previous = get_run_context()
    try:
        set_run_context(RunContext(platform_config=config, tracing_provider=InMemoryTracingProvider))
        agent = Agent(name="test", model=model, max_tokens=1024)
        result = await agent(prompt="hello").collect()
        assert result.status.code == "success", result.error
        assert result.output is not None
    finally:
        set_run_context(previous)
