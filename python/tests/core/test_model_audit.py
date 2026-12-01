"""Live audits must distinguish retirement from account and deployment failures."""

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest
import yaml


@pytest.fixture
def audit(monkeypatch):
    path = Path(__file__).resolve().parents[3] / "scripts/audit_models.py"
    spec = importlib.util.spec_from_file_location("audit_models", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("status_code", [401, 403, 408, 429, 500, 503])
def test_account_and_transient_errors_are_unverified(audit, status_code):
    assert audit._classify_error(
        "request failed", status_code, requires_activation=False, dedicated_only=False,
        catalog=None, api_name="test",
    ) == audit.Status.SKIPPED


@pytest.mark.parametrize("status_code,dedicated,expected", [
    (404, False, "dead"),
    (404, True, "dedicated_only"),
    (410, False, "dead"),
    (410, True, "dead"),
])
def test_missing_serverless_deployment_is_not_a_retired_model(audit, status_code, dedicated, expected):
    assert audit._classify_error(
        "Model not found, inaccessible, and/or not deployed", status_code,
        requires_activation=False, dedicated_only=dedicated, catalog=None, api_name="test",
    ).value == expected


@pytest.mark.parametrize("dedicated,expected", [(True, "dedicated_only"), (False, "skipped")])
def test_stopped_endpoint_is_not_dead(audit, dedicated, expected):
    assert audit._classify_error(
        '{"code":"endpoint_not_ready"}', 400, requires_activation=False,
        dedicated_only=dedicated, catalog=None, api_name="test",
    ).value == expected


def test_activation_required_still_classified_before_access_errors(audit):
    assert audit._classify_error(
        "ModelNotOpen: activate this model", 403, requires_activation=True,
        dedicated_only=False, catalog=None, api_name="test",
    ) == audit.Status.ACTIVATION_REQUIRED


def test_summary_does_not_count_unverified_models_as_available(audit, capsys):
    audit._print_summary([
        audit.ModelResult(str(i), "test", str(i), status)
        for i, status in enumerate([audit.Status.OK, audit.Status.SKIPPED, audit.Status.NO_KEY])
    ])
    output = capsys.readouterr().out
    assert "3 models" in output
    assert "1 OK" in output
    assert "1 SKIPPED, 1 NO_KEY" in output
    assert "unverified, not confirmed available" in output


def test_google_model_listing_serializes_the_probed_alias(monkeypatch, capsys):
    from timbal.codegen.__main__ import main

    monkeypatch.setattr(sys, "argv", ["timbal-codegen", "get-models", "--provider", "google"])
    main()
    models = json.loads(capsys.readouterr().out)["models"]
    flash = next(model for model in models if model["id"] == "google/gemini-2.5-flash")
    assert "none" in flash["reasoning_efforts"] and "xhigh" in flash["reasoning_efforts"]


@pytest.mark.parametrize("date_literal, valid", [('"2026-12-01"', True), ("2026-12-01", False)])
def test_reroute_dates_must_be_json_serializable(audit, date_literal, valid):
    model = yaml.safe_load(f"id: test/alias\nroutes_to: test/target\nroutes_from: {date_literal}")
    assert (audit._check_effort_fields(model) == []) is valid


async def test_probe_writes_results_only_for_the_endpoint_tested(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts"))
    import probe_reasoning_efforts as probe

    def respond(request):
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        assert body["input"] == "ping"
        assert "messages" not in body and "reasoning_effort" not in body
        effort = body.get("reasoning", {}).get("effort")
        return httpx.Response(200 if effort in (None, "max") else 400, json={})

    model = {"id": "openai/model", "provider": "openai"}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await probe._probe_model(client, "https://example.test/v1", "key", model, "responses")
    assert result.efforts == ["max"]

    catalog = tmp_path / "models.yaml"
    catalog.write_text("models:\n- id: openai/model\n  capabilities: [reasoning]\n  reasoning_efforts: [low]\n")
    monkeypatch.setattr(probe, "MODELS_YAML", catalog)
    probe._write([result])
    [entry] = yaml.safe_load(catalog.read_text())["models"]
    assert entry["responses_reasoning_efforts"] == ["max"]
    assert entry["reasoning_efforts"] == ["low"]

    # Saved reports from before --api was added contain Chat Completions results.
    probe._write([probe.Probe(**{"model_id": model["id"], "accepted": ["medium"]})])
    [entry] = yaml.safe_load(catalog.read_text())["models"]
    assert entry["responses_reasoning_efforts"] == ["max"]
    assert entry["reasoning_efforts"] == ["medium"]
