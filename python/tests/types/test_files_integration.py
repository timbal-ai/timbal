import os
from dataclasses import replace
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
from timbal import Agent
from timbal.types import File
from timbal.types.events import OutputEvent

pytestmark = pytest.mark.integration

_MODEL_ENV_KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GEMINI_API_KEY",
}


def _provider_api_key_env(model: str) -> str | None:
    provider = model.split("/", 1)[0]
    return _MODEL_ENV_KEYS.get(provider)


def _llm_credentials_available(model: str) -> bool:
    env_key = _provider_api_key_env(model)
    if env_key and os.getenv(env_key):
        return True
    try:
        from timbal.state.config_loader import resolve_platform_config

        cfg = resolve_platform_config()
    except Exception:
        return False
    return cfg is not None and cfg.auth is not None


def _assert_agent_answer(res: OutputEvent, expected: str) -> None:
    assert res.status.code == "success", res.error
    assert res.error is None, res.error
    assert res.output is not None, res.error
    assert expected in res.output.content[0].text


@pytest.fixture(
    params=[
        "openai/gpt-4o-mini",
        "openai/gpt-4o-mini-responses",
        "google/gemini-3.1-flash-lite",
        "anthropic/claude-sonnet-5",
        # ? Add more tests for other models.
    ]
)
def model(request, monkeypatch):
    model_name = request.param
    if not _llm_credentials_available(model_name):
        env_key = _provider_api_key_env(model_name) or "provider API key"
        pytest.skip(f"{env_key} not set and no platform credentials available for {model_name}")
    if model_name.startswith("openai/"):
        from timbal.core.llm import router

        # The router reads its API and proxy path at import time.
        responses = model_name.endswith("-responses")
        monkeypatch.setattr(router, "TIMBAL_OPENAI_API", "responses" if responses else "chat_completions")
        proxy = "openai-responses" if responses else "openai-completions"
        monkeypatch.setitem(router._PROVIDERS, "openai", replace(router._PROVIDERS["openai"], proxy_name=proxy))
        return model_name.removesuffix("-responses")
    return model_name


@pytest.fixture(scope="module", params=["path", "url"])
def source(request):
    """Send the same checked-in files as local paths and HTTP downloads."""
    root = Path(__file__).parent.parent / "fixtures"
    if request.param == "path":
        yield root.joinpath
        return

    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield lambda name: f"http://127.0.0.1:{server.server_port}/{name}"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.asyncio
async def test_png(model, source) -> None:
    agent = Agent(name="agent", model=model, max_tokens=10000)

    prompt = [File.validate(source("test.png")), "What's Bob's score?"]

    res = await agent(prompt=prompt).collect()
    _assert_agent_answer(res, "87")


@pytest.mark.asyncio
async def test_pdf(model, source) -> None:
    agent = Agent(name="agent", model=model, max_tokens=10000)

    prompt = [File.validate(source("test.pdf")), "What's Bob's score?"]

    res = await agent(prompt=prompt).collect()
    _assert_agent_answer(res, "87.2")


@pytest.mark.asyncio
async def test_md(model, source) -> None:
    agent = Agent(name="agent", model=model, max_tokens=10000)

    prompt = [File.validate(source("test.md")), "What's Alice's age?"]

    res = await agent(prompt=prompt).collect()
    _assert_agent_answer(res, "28")


@pytest.mark.asyncio
async def test_csv(model, source) -> None:
    agent = Agent(name="agent", model=model, max_tokens=10000)

    prompt = [File.validate(source("test.csv")), "What's Bob's full name?"]

    res = await agent(prompt=prompt).collect()
    assert res.status.code == "success", res.error
    assert res.output is not None, res.error
    assert "bob johnson" in res.output.content[0].text.lower()


@pytest.mark.asyncio
async def test_tsv(model, source) -> None:
    agent = Agent(name="agent", model=model, max_tokens=10000)

    prompt = [File.validate(source("test.tsv")), "What's Bob's full name?"]

    res = await agent(prompt=prompt).collect()
    assert res.status.code == "success", res.error
    assert res.output is not None, res.error
    assert "bob johnson" in res.output.content[0].text.lower()


@pytest.mark.asyncio
async def test_jsonl(model, source) -> None:
    agent = Agent(name="agent", model=model, max_tokens=10000)

    prompt = [File.validate(source("test.jsonl")), "What's Alice's score?"]

    res = await agent(prompt=prompt).collect()
    _assert_agent_answer(res, "95.5")


@pytest.mark.asyncio
async def test_json(model, source) -> None:
    agent = Agent(name="agent", model=model, max_tokens=10000)

    prompt = [File.validate(source("test.json")), "Is Bob still active?"]

    res = await agent(prompt=prompt).collect()
    assert res.status.code == "success", res.error
    assert res.output is not None, res.error
    assert "no" in res.output.content[0].text.lower()


@pytest.mark.asyncio
async def test_xlsx(model, source) -> None:
    agent = Agent(name="agent", model=model, max_tokens=10000)

    prompt = [File.validate(source("test.xlsx")), "What's Alice's score?"]

    res = await agent(prompt=prompt).collect()
    _assert_agent_answer(res, "95.5")


@pytest.mark.asyncio
async def test_docx(model, source) -> None:
    agent = Agent(name="agent", model=model, max_tokens=10000)

    prompt = [File.validate(source("test.docx")), "What's Bob's full name?"]

    res = await agent(prompt=prompt).collect()
    assert res.status.code == "success", res.error
    assert res.output is not None, res.error
    assert "bob johnson" in res.output.content[0].text.lower()
