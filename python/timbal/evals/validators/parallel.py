from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field

from ...state.tracing.span import Span
from ...state.tracing.trace import Trace
from ._spans import get_span_name, validate_parallel_spans
from .base import BaseValidator
from .context import ValidationContext


@dataclass
class ParallelPattern:
    """One unordered group. Checks on the same step must all pass on the same call."""

    span_names: list[str]
    required: Counter[str]
    occurrences: list[int]
    tolerance_ms: int = 0
    checks: dict[int, list[BaseValidator]] = field(default_factory=dict)

    @classmethod
    def parse(cls, value: Any) -> "ParallelPattern":
        tolerance = value.get("tolerance", 0) if isinstance(value, dict) else 0
        steps = value.get("spans") if isinstance(value, dict) else value
        if not isinstance(steps, list):
            raise ValueError(f"expected a list of parallel spans, got {steps!r}")
        names = []
        for step in steps:
            if isinstance(step, str):
                names.append(step)
            elif isinstance(step, dict) and len(step) == 1:
                names.append(next(iter(step)))
            else:
                raise ValueError(f"invalid item in parallel!: {step}")
        required = Counter()
        occurrences = []
        for name in names:
            occurrences.append(required[name])
            required[name] += 1
        return cls(names, required, occurrences, tolerance)

    async def match(
        self, source: ValidationContext, spans: list[Span], *, nested: bool = False, cache: dict | None = None
    ) -> dict[int, Trace]:
        """Match a fixed sequence slice, or any overlapping subset for a standalone group."""
        required = self.required
        candidates: dict[str, list[Span]] = {name: [] for name in required}
        for span in spans:
            name = get_span_name(span.path)
            if name in candidates:
                candidates[name].append(span)
        extra = False
        for name, count in required.items():
            found = len(candidates[name])
            if found < count:
                raise AssertionError(f"missing spans: expected {count} calls to '{name}', got {found}")
            if found > count:
                extra = True

        # If every call is needed, timing is independent of the assignment.
        if not extra:
            selected = (
                spans if len(spans) == len(self.span_names) else [s for group in candidates.values() for s in group]
            )
            ok, error = validate_parallel_spans(selected, self.tolerance_ms, label=" in parallel!" if nested else "")
            if not ok:
                raise AssertionError(error)
            if not self.checks:
                return {}
            return await self._assign(candidates, cache if cache is not None else {}, source)

        # Every overlapping set contains the latest start time of its members. Try those
        # windows instead of enumerating combinations of extra calls.
        cache = {}
        failure = None
        for start in sorted({s.t0 for group in candidates.values() for s in group}):
            window = {
                name: [s for s in group if s.t0 <= start and (s.t1 is None or start <= s.t1 + self.tolerance_ms)]
                for name, group in candidates.items()
            }
            if all(len(window[name]) >= count for name, count in required.items()):
                try:
                    return await self._assign(window, cache, source) if self.checks else {}
                except AssertionError as exc:
                    failure = str(exc)
        raise AssertionError(failure or f"spans {self.span_names} did not run in parallel")

    async def _check(self, step: int, span: Span, source: ValidationContext) -> dict[int, Trace] | str:
        """Check the whole expectation on one call. Only assertion failures rule out a candidate."""
        ctx = ValidationContext(trace=source.subtree(span))
        for check in self.checks[step]:
            try:
                await check(ctx)
            except AssertionError as exc:
                return f"{check.target} {check.name} {exc}"
            ctx.matched[id(check)] = ctx.trace
        return ctx.matched

    async def _assign(
        self, candidates: dict[str, list[Span]], cache: dict, source: ValidationContext
    ) -> dict[int, Trace]:
        # Counts already reserve enough calls for bare names. Only checked steps need assignments.
        owners: dict[str, int] = {}

        def choices(pos: int) -> Iterator[Span]:
            # Keep a valid occurrence match, especially for paid judges. Only try to move
            # a previous match when no free call works.
            options = candidates[self.span_names[pos]]
            preferred = options[self.occurrences[pos]]
            if preferred.call_id not in owners:
                yield preferred
            for other in options:
                if other is not preferred and other.call_id not in owners:
                    yield other
            for other in options:
                if other.call_id in owners:
                    yield other

        async def place(step: int) -> None:
            # Search for a free call. A previous owner may move to another matching call.
            queue = [step]
            previous = {}
            detail = "no unused matching call"
            for pos in queue:
                for span in choices(pos):
                    call = span.call_id
                    owner = owners.get(call)
                    if owner is not None and (owner == pos or owner in previous):
                        continue
                    key = (pos, call)
                    if key not in cache:
                        cache[key] = await self._check(pos, span, source)
                    if isinstance(cache[key], str):
                        detail = cache[key]
                    elif owner is not None:
                        previous[owner] = (pos, call)
                        queue.append(owner)
                    else:
                        # Shift the chain of matches back to the original step.
                        while pos != step:
                            owners[call] = pos
                            pos, call = previous[pos]
                        owners[call] = step
                        return
            raise AssertionError(f"No distinct match for {self.span_names[step]} at step {step + 1}: {detail}")

        for step in self.checks:
            await place(step)
        # Publish only the winning calls, including any checks their nested flows selected.
        matched = {}
        for call, pos in owners.items():
            matched.update(cache[pos, call])
        return matched


class FlowValidator(BaseValidator):
    """Groups use the sequence step index, or zero for a standalone parallel!."""

    groups: dict[int, ParallelPattern] = Field(default_factory=dict, exclude=True, repr=False)

    def group(self, index: int, value: Any) -> ParallelPattern:
        if index not in self.groups:
            self.groups[index] = ParallelPattern.parse(value)
        return self.groups[index]

    def iter_checks(self) -> Iterator[BaseValidator]:
        for group in self.groups.values():
            for checks in group.checks.values():
                for check in checks:
                    yield check
                    if isinstance(check, FlowValidator):
                        yield from check.iter_checks()


class ParallelValidator(FlowValidator):
    """Check that distinct calls satisfy the expectations and overlap in time."""

    name: Literal["parallel!"] = "parallel!"  # type: ignore

    async def __call__(self, ctx: ValidationContext) -> None:
        group = self.group(0, self.value)
        ctx.matched.update(await group.match(ctx, ctx.trace.get_level(self.target)))
