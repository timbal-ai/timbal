import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from ...state.tracing.span import Span
from ._spans import get_span_name
from .context import ValidationContext
from .parallel import FlowValidator, ParallelPattern


@dataclass
class AnyPattern:
    """Represents an any! pattern with optional content restrictions."""

    min: int = 1
    max: int | float = float("inf")
    contains: list[str] | None = None
    not_contains: list[str] | None = None

    def validate_spans(self, span_names: list[str]) -> bool:
        """Check if the given spans satisfy the content restrictions."""
        if self.contains:
            for required in self.contains:
                if required not in span_names:
                    return False
        if self.not_contains:
            for forbidden in self.not_contains:
                if forbidden in span_names:
                    return False
        return True


def _parse_wildcard(s: str) -> AnyPattern | None:
    """Parse wildcard string patterns into AnyPattern.

    Supported patterns:
        - ".."      -> any!(min=1, max=1)    - match exactly 1 span
        - "..."     -> any!(min=0, max=inf)  - match any number of spans
        - "..N"     -> any!(min=0, max=N)    - match at most N spans
        - "n.."     -> any!(min=n, max=inf)  - match at least n spans
        - "n..N"    -> any!(min=n, max=N)    - match between n and N spans

    Returns:
        AnyPattern if pattern matches, None otherwise
    """
    # .. -> exactly 1
    if s == "..":
        return AnyPattern(min=1, max=1)

    # ... -> any number (0+)
    if s == "...":
        return AnyPattern(min=0, max=float("inf"))

    # ..N -> at most N (0 to N)
    match = re.match(r"^\.\.(\d+)$", s)
    if match:
        return AnyPattern(min=0, max=int(match.group(1)))

    # n.. -> at least n (n to inf)
    match = re.match(r"^(\d+)\.\.$", s)
    if match:
        return AnyPattern(min=int(match.group(1)), max=float("inf"))

    # n..N -> between n and N
    match = re.match(r"^(\d+)\.\.(\d+)$", s)
    if match:
        return AnyPattern(min=int(match.group(1)), max=int(match.group(2)))

    return None


class SeqValidator(FlowValidator):
    """Sequence validator - checks if trace spans match a sequence pattern.

    Uses dynamic programming to match patterns against trace spans,
    avoiding greedy matching pitfalls.

    The value should be a list of patterns where each pattern can be:
    - A string: exact span name match
    - A dict with "any!": wildcard pattern with min/max and restrictions

    Example YAML:
    ```yaml
    seq!:
      - llm
      - any!:
          min: 1
          max: 3
          contains: [validate_input]
          not_contains: [error]
      - search_products
      - llm
    ```
    """

    name: Literal["seq!"] = "seq!"  # type: ignore

    def _parse_patterns(self) -> list[str | AnyPattern | ParallelPattern]:
        """Parse the pattern list into pattern objects."""
        if not isinstance(self.value, list):
            raise ValueError(f"expected list of patterns, got {type(self.value).__name__}")

        patterns: list[str | AnyPattern | ParallelPattern] = []
        for index, item in enumerate(self.value):
            if isinstance(item, str):
                # Check for wildcard patterns
                pattern = _parse_wildcard(item)
                if pattern:
                    patterns.append(pattern)
                else:
                    # Exact match pattern
                    patterns.append(item)
            elif isinstance(item, dict):
                # Could be any!, parallel!, or a span name with nested validators
                if "any!" in item:
                    any_spec = item["any!"]
                    if isinstance(any_spec, dict):
                        pattern = AnyPattern(
                            min=any_spec.get("min", 1),
                            max=any_spec.get("max", float("inf")),
                            contains=any_spec.get("contains"),
                            not_contains=any_spec.get("not_contains"),
                        )
                    else:
                        # Simple any! without restrictions
                        pattern = AnyPattern()
                    patterns.append(pattern)
                elif "parallel!" in item:
                    patterns.append(self.group(index, item["parallel!"]))
                elif index in self.groups:
                    patterns.append(self.groups[index])
                elif len(item) == 1:
                    # Span name with nested validators (e.g., "get_datetime: {...}")
                    span_name = next(iter(item.keys()))
                    patterns.append(span_name)
                else:
                    raise ValueError(f"unknown pattern type in seq!: {item}")
            else:
                raise ValueError(f"invalid pattern in seq!: {item}")

        return patterns

    async def _match(self, patterns, spans: list[Span], ctx: ValidationContext) -> None:
        """Keep the checks for each reachable prefix, so wildcards cannot move a matched group."""
        span_names = [get_span_name(s.path) for s in spans]
        reachable = {0: {}}
        for pattern in patterns:
            error = None
            following = {}
            cache = {}
            for start, matched in reachable.items():
                if isinstance(pattern, ParallelPattern):
                    end = start + len(pattern.span_names)
                    names = span_names[start:end]
                    if names != pattern.span_names and Counter(names) != pattern.required:
                        continue
                    try:
                        checks = await pattern.match(ctx.trace, spans[start:end], nested=True, cache=cache)
                    except AssertionError as exc:
                        error = str(exc)
                        continue
                    following[end] = matched | checks
                elif isinstance(pattern, AnyPattern):
                    stop = int(min(len(spans), start + pattern.max))
                    for end in range(start + pattern.min, stop + 1):
                        if end not in following and pattern.validate_spans(span_names[start:end]):
                            following[end] = matched
                elif start < len(spans) and pattern == span_names[start]:
                    following[start + 1] = matched
            reachable = following
            if not reachable:
                if error:
                    raise AssertionError(error)
                break

        if spans and len(spans) in reachable:
            ctx.matched.update(reachable[len(spans)])
            return

        # Generate helpful error message with pattern details
        pattern_strs = []
        for p in patterns:
            if isinstance(p, AnyPattern):
                if p.min == p.max:
                    pattern_strs.append(f"any({p.min})")
                elif p.max == float("inf"):
                    pattern_strs.append(f"any({p.min}+)")
                else:
                    pattern_strs.append(f"any({p.min}-{p.max})")
            elif isinstance(p, ParallelPattern):
                pattern_strs.append(f"parallel({', '.join(p.span_names)})")
            else:
                pattern_strs.append(str(p))

        actual = f"({' -> '.join(span_names)})" if spans else f"no spans at target '{self.target}'"
        raise AssertionError(f"expected sequence ({' -> '.join(pattern_strs)}) but got {actual}")

    async def __call__(self, ctx: ValidationContext) -> None:
        """Check if trace spans match the sequence pattern.

        Raises:
            AssertionError: If sequence doesn't match.
        """
        # Parse patterns from value
        try:
            patterns = self._parse_patterns()
        except Exception as e:
            raise AssertionError(f"failed to parse patterns: {e}") from e

        if not patterns:
            raise AssertionError(f"no patterns defined in seq! value: {self.value}")
        await self._match(patterns, ctx.trace.get_level(self.target), ctx)
