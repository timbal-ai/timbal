from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SkipValidation, computed_field, model_validator

from ..core.runnable import Runnable
from ..state.tracing.span import Span
from .validators import BaseValidator, parse_validator
from .validators.parallel import FlowValidator

logger = structlog.get_logger("timbal.evals.models")


SPAN_PROPERTIES = frozenset(Span.model_fields.keys())
FLOW_VALIDATORS = frozenset(["seq!", "parallel!", "any!"])


class Eval(BaseModel):
    """A single eval test case."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    path: Path
    name: str
    description: str | None = None
    tags: list[str] = Field(default_factory=list)

    timeout: float | None = None
    env: dict[str, str] = Field(default_factory=dict)

    params: dict[str, Any] = Field(default_factory=dict)

    runnable: Runnable

    # Parsed validators stored privately
    _validators: list = PrivateAttr(default_factory=list)
    # Invalid validators that failed to parse (stored as dicts with target, name, value, path_key)
    _invalid_validators: list[dict[str, Any]] = PrivateAttr(default_factory=list)

    @model_validator(mode="after")
    def parse_validators(self) -> "Eval":
        if not isinstance(self.model_extra, dict):
            return self

        self._invalid_validators = []

        def parse_steps(flow: FlowValidator) -> list[BaseValidator]:
            counters: dict[str, int] = {}

            def checks_for(step):
                name = step if isinstance(step, str) else next(iter(step))
                index = counters.get(name, 0)
                counters[name] = index + 1
                props = step.get(name) if isinstance(step, dict) else None
                if isinstance(props, dict):
                    return dfs(f"{flow.target}.{name}", f"{flow.path_key}.{name}#{index}", props)
                return []

            nested = []
            steps = [{"parallel!": flow.value}] if flow.name == "parallel!" else flow.value
            if not isinstance(steps, list):
                raise ValueError("expected a list of steps")
            has_parallel = flow.name == "seq!" and any(isinstance(s, dict) and "parallel!" in s for s in steps)
            for index, step in enumerate(steps):
                if isinstance(step, dict) and "parallel!" in step:
                    value = step["parallel!"]
                    group = flow.group(index, value)
                    members = value["spans"] if isinstance(value, dict) else value
                    for pos, member in enumerate(members):
                        if checks := checks_for(member):
                            group.checks[pos] = checks
                elif isinstance(step, str) or (isinstance(step, dict) and len(step) == 1 and "any!" not in step):
                    checks = checks_for(step)
                    # A wildcard or a parallel group can consume earlier calls of this same tool.
                    if has_parallel and checks and not any(isinstance(c, FlowValidator) for c in checks):
                        flow.group(index, [step]).checks[0] = checks
                    else:
                        nested.extend(checks)
            return nested

        def dfs(target: str, path_key: str, spec: dict[str, Any]) -> list[BaseValidator]:
            validators = []
            for key, value in spec.items():
                if key.endswith("!"):
                    data = {"target": target, "name": key, "value": value, "path_key": path_key}
                    try:
                        validator = parse_validator(data)
                        nested = parse_steps(validator) if isinstance(validator, FlowValidator) else []
                    except (ValueError, KeyError, TypeError):
                        logger.warning("Invalid validator", target=target, name=key)
                        self._invalid_validators.append(data)
                        continue
                    validators.append(validator)
                    validators.extend(nested)
                elif isinstance(value, (dict, list)):
                    for item in value if isinstance(value, list) else [value]:
                        if isinstance(item, dict):
                            validators.extend(dfs(f"{target}.{key}", f"{path_key}.{key}", item))
                else:
                    logger.warning("Invalid eval property", target=target, key=key, value=value)
            return validators

        root_path = self.runnable._path
        self._validators = dfs(root_path, root_path, self.model_extra)
        return self

    def iter_validators(self):
        """Include individual checks in reports even when their group evaluated them during matching."""
        for validator in self._validators:
            yield validator, False
            if isinstance(validator, FlowValidator):
                for group in validator.groups.values():
                    for checks in group.checks.values():
                        for check in checks:
                            yield check, True


class EvalError(BaseModel):
    """Error from a failed eval run."""

    type: str
    message: str
    traceback: str | None = None


class ValidatorResult(BaseModel):
    """Result of a single validator execution."""

    target: str
    name: str
    value: Any = None
    passed: bool
    path_key: str = ""  # Unique path key with indices
    error: str | None = None
    traceback: str | None = None
    actual_value: Any = None  # The actual value that was validated
    evaluated: bool = True  # Whether the validator was actually executed


class EvalResult(BaseModel):
    """Result of a single eval run."""

    eval: SkipValidation[Eval]
    passed: bool
    agent_output: Any | None = None
    duration: float = 0.0
    error: SkipValidation[EvalError | None] = None
    validator_results: list[ValidatorResult] = Field(default_factory=list)
    captured_stdout: str = ""
    captured_stderr: str = ""

    # ACE tracking
    ace_context: list[dict[str, Any]] = Field(default_factory=list)
    ace_active_policies: list[str] = Field(default_factory=list)
    ace_policies: list[str] = Field(default_factory=list)


class EvalSummary(BaseModel):
    """Summary of all eval runs."""

    results: list[EvalResult] = []

    @computed_field
    @property
    def total_duration(self) -> float:
        return sum(r.duration for r in self.results)

    @computed_field
    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @computed_field
    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    @computed_field
    @property
    def total(self) -> int:
        return len(self.results)
