"""Offline checks for recurring documentation failures.

The repository test executes Python snippets with TestModel and no network.
"""

import importlib.util
import json
import socket
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit_docs", ROOT / "scripts/audit_docs.py")
assert spec and spec.loader
audit_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_docs)


@pytest.fixture
def docs_fixture(tmp_path):
    docs = tmp_path / "docs"
    (docs / "models").mkdir(parents=True)
    (docs / "api-reference").mkdir()
    (docs / "docs.json").write_text(
        json.dumps({"navigation": {"pages": ["index", "models/example"]}}),
        encoding="utf-8",
    )
    (docs / "api-reference/openapi.json").write_text('{"paths": {}}', encoding="utf-8")
    (docs / "index.mdx").write_text(
        '---\ntitle: "Café 🎙️"\n---\n[Models](/models/example)\n```python\nfrom timbal import Agent\n```\n',
        encoding="utf-8",
    )
    (docs / "models/example.mdx").write_text(
        '---\ntitle: "Models"\n---\n<Card>\n`openai/example`\n'
        "&#36;2 input / &#36;10 output; cached input &#36;0.1\n"
        "Above 272K: &#36;4 / &#36;15\n</Card>\n",
        encoding="utf-8",
    )
    catalog = tmp_path / "models.yaml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "openai/example",
                        "input_price": 2,
                        "output_price": 10,
                        "cached_input_price": 0.1,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return docs, catalog


def test_audit_accepts_unicode_and_base_price_before_long_context(docs_fixture):
    errors, counts = audit_docs.audit(*docs_fixture, runtime=True)
    assert errors == []
    assert counts["price_pairs"] == 1
    assert counts["cache_prices"] == 1


def test_audit_reads_third_price_in_input_output_cache_triple(docs_fixture):
    docs, catalog = docs_fixture
    (docs / "models/example.mdx").write_text(
        '---\ntitle: "Models"\n---\n<Card>\n`openai/example`\n'
        "Standard input / output / cached input: &#36;2 / &#36;10 / &#36;0.1\n</Card>\n",
        encoding="utf-8",
    )
    errors, counts = audit_docs.audit(docs, catalog)
    assert errors == []
    assert counts["cache_prices"] == 1


@pytest.mark.parametrize(
    ("bad_content", "expected"),
    [
        ("```python\nagent = Agent(\n```", "Python syntax"),
        ("```python\nfrom timbal.platform.kbs.tables import query\n```", "cannot import"),
        ("```python\nfrom timbal import NotAnExport\n```", "missing import"),
        ('```python\nprint("unterminated fence")', "unclosed code fence"),
        ("[Gone](/missing-page)", "broken local link"),
        ('```python\nmodel="openai/retired-model"\n```', "model not in catalog"),
    ],
)
def test_audit_rejects_broken_examples(docs_fixture, bad_content, expected):
    docs, catalog = docs_fixture
    (docs / "index.mdx").write_text('---\ntitle: "Example"\n---\n' + bad_content, encoding="utf-8")
    errors, _ = audit_docs.audit(docs, catalog, runtime=True)
    assert any(expected in error for error in errors)


def test_audit_rejects_navigation_api_and_price_drift(docs_fixture):
    docs, catalog = docs_fixture
    (docs / "index.mdx").write_text(
        '---\ntitle: "API"\nopenapi: "POST /removed"\n---\n',
        encoding="utf-8",
    )
    (docs / "orphan.mdx").write_text('---\ntitle: "Orphan"\n---\n', encoding="utf-8")
    card = docs / "models/example.mdx"
    card.write_text(
        card.read_text(encoding="utf-8").replace("&#36;10", "&#36;11").replace("&#36;0.1", "&#36;0.2"), encoding="utf-8"
    )
    errors, _ = audit_docs.audit(docs, catalog)
    for expected in ("unlisted page", "unknown OpenAPI operation", "card prices", "cached input"):
        assert any(expected in error for error in errors)


def test_snippet_cleanup_closes_only_its_own_databases(docs_fixture, monkeypatch):
    import sqlite3

    from timbal.state.tracing.providers import sqlite

    docs, catalog = docs_fixture
    outside = sqlite.database(docs.parent / "outside.db")
    opened = []
    database = sqlite.database

    def track(path):
        db = database(path)
        opened.append(db)
        return db

    monkeypatch.setattr(sqlite, "database", track)
    (docs / "index.mdx").write_text(
        '---\ntitle: "Example"\n---\n'
        "```python\nfrom timbal.state.tracing.providers import sqlite\nsqlite.database('example.db')\n```\n",
        encoding="utf-8",
    )
    errors, _ = audit_docs.audit(docs, catalog, execute=True)
    assert errors == []
    (example,) = opened
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        example.conn.execute("SELECT 1")
    assert example not in sqlite._DATABASES.values()
    assert outside.conn.execute("SELECT 1").fetchone() == (1,)


def test_repository_docs_pass_offline_audit():
    errors, _ = audit_docs.audit(ROOT / "docs", ROOT / "python/timbal/models.yaml", runtime=True, execute=True)
    assert errors == []


def test_listed_markdown_page_is_not_missing_or_unlisted(docs_fixture):
    docs, catalog = docs_fixture
    config = json.loads((docs / "docs.json").read_text(encoding="utf-8"))
    config["navigation"]["pages"].append("notes")
    (docs / "docs.json").write_text(json.dumps(config), encoding="utf-8")
    (docs / "notes.md").write_text('---\ntitle: "Notes"\n---\n', encoding="utf-8")
    errors, _ = audit_docs.audit(docs, catalog)
    assert errors == []


def test_unlisted_markdown_is_reported_once(docs_fixture):
    docs, catalog = docs_fixture
    (docs / "notes.md").write_text('---\ntitle: "Notes"\n---\n', encoding="utf-8")
    errors, _ = audit_docs.audit(docs, catalog)
    assert [error for error in errors if "notes" in error] == ["navigation: unlisted page notes"]


def test_collector_collect_runs_and_direct_collect_does_not(docs_fixture):
    docs, catalog = docs_fixture
    (docs / "index.mdx").write_text(
        '---\ntitle: "Example"\n---\n'
        "```python\n"
        "from timbal import Agent\n"
        "from timbal.core import TestModel\n"
        "agent = Agent(name='demo', model=TestModel(responses=['ok']))\n"
        "run = agent(prompt='hi')\n"
        "```\n"
        "```python\n"
        "import asyncio\n"
        "async def main():\n"
        "    result = await run.collect()\n"
        "    assert result.output.collect_text() == 'ok'\n"
        "asyncio.run(main())\n"
        "```\n"
        "```python\n"
        "import asyncio\n"
        "async def bad():\n"
        "    await agent.collect(prompt='hi')\n"
        "asyncio.run(bad())\n"
        "```\n",
        encoding="utf-8",
    )
    errors, _ = audit_docs.audit(docs, catalog, execute=True)
    assert any("agent.collect()" in error for error in errors)
    assert not any("run.collect" in error for error in errors)


def test_rebound_name_with_error_status_is_reported(docs_fixture):
    docs, catalog = docs_fixture
    (docs / "index.mdx").write_text(
        '---\ntitle: "Example"\n---\n'
        "```python\n"
        "class _Status:\n"
        "    code = 'success'\n"
        "class _Event:\n"
        "    def __init__(self, code):\n"
        "        self.status = _Status()\n"
        "        self.status.code = code\n"
        "        self.error = {'message': 'boom'}\n"
        "result = _Event('success')\n"
        "```\n"
        "```python\n"
        "note = 'status quo'\n"
        "result = _Event('error')\n"
        "```\n",
        encoding="utf-8",
    )
    errors, _ = audit_docs.audit(docs, catalog, execute=True)
    assert any("status is error" in error for error in errors)


def test_snippet_that_reads_status_is_left_alone(docs_fixture):
    docs, catalog = docs_fixture
    (docs / "index.mdx").write_text(
        '---\ntitle: "Example"\n---\n'
        "```python\n"
        "class _Status:\n"
        "    code = 'error'\n"
        "class _Event:\n"
        "    status = _Status()\n"
        "    error = {'message': 'boom'}\n"
        "result = _Event()\n"
        "assert result.status.code == 'error'\n"
        "```\n",
        encoding="utf-8",
    )
    errors, _ = audit_docs.audit(docs, catalog, execute=True)
    assert errors == []


def test_netblock_allows_loopback_and_blocks_other_hosts():
    snippets = audit_docs._load_docs_snippets()
    with snippets._NetBlock():
        left, right = socket.socketpair()
        left.close()
        right.close()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        try:
            try:
                sock.connect(("127.0.0.1", 1))
            except OSError as exc:
                assert "network blocked" not in str(exc)
        finally:
            sock.close()
        blocked = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocked.settimeout(0.5)
        try:
            with pytest.raises(OSError, match="network blocked"):
                blocked.connect(("1.2.3.4", 80))
        finally:
            blocked.close()
        with pytest.raises(OSError, match="network blocked"):
            socket.create_connection(("8.8.8.8", 53), timeout=0.5)
