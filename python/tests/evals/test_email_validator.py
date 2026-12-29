import sys

import pytest
from timbal.evals.validators import parse_validator
from timbal.evals.validators.context import ValidationContext
from timbal.evals.validators.email import _email_adapter
from timbal.state.tracing.trace import Trace


def test_optional_email_dependency(monkeypatch):
    _email_adapter.cache_clear()
    monkeypatch.setitem(sys.modules, "email_validator", None)
    with pytest.raises(ImportError, match=r"timbal\[evals\]"):
        _email_adapter()
    assert parse_validator({"name": "eq!", "target": "writer.output", "value": "ok"}).value == "ok"


@pytest.mark.parametrize("valid", [True, False])
async def test_email_validation(valid, monkeypatch):
    pytest.importorskip("email_validator")
    value = "example@example.org" if valid else "no-at-sign"
    monkeypatch.setattr("timbal.evals.utils.resolve_target", lambda *_: (None, value))
    ctx = ValidationContext(trace=Trace())
    validator = parse_validator({"name": "email!", "target": "writer.output", "value": valid})
    await validator(ctx)
    validator.value = not valid
    with pytest.raises(AssertionError):
        await validator(ctx)
