"""Keyword allow/block lists — the simplest deterministic rail."""

import re
from typing import Any

from pydantic import Field

from ..types import Guardrail, GuardrailMatch, GuardrailStage

__all__ = ["KeywordGuard"]


class KeywordGuard(Guardrail):
    """Trigger on banned words or phrases (literal or regex).

    ```python
    KeywordGuard(banned=["acme corp", r"project\\s+titan"], action="block")
    KeywordGuard(banned=["internal codename"], action="redact")
    ```
    """

    name: str = "keyword_guard"
    stages: set[GuardrailStage] = Field(default_factory=lambda: {GuardrailStage.INPUT, GuardrailStage.MODEL_OUTPUT})
    action: str = "block"
    banned: list[str] = Field(default_factory=list)
    """Banned terms. Each entry is a case-insensitive regex; plain words work as-is."""
    case_sensitive: bool = False

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        if not self.banned:
            raise ValueError("KeywordGuard requires at least one banned term.")
        flags = 0 if self.case_sensitive else re.IGNORECASE
        self._compiled = [re.compile(term, flags) for term in self.banned]

    def detect(self, text: str) -> list[GuardrailMatch]:
        return [match for group in self._find(text) for match in group]

    def _find(self, text: str, start: int = 0, skips: list[int] | None = None) -> list[list[GuardrailMatch]]:
        # Patterns have independent non-overlapping searches, even when their matches overlap each other.
        return [
            [
                GuardrailMatch(kind="keyword", start=m.start(), end=m.end(), text=m.group())
                for m in pattern.finditer(text, start + (skips[i] if skips else 0))
            ]
            for i, pattern in enumerate(self._compiled)
        ]

    def _scrub_window(
        self, text: str, start: int, limit: int, boundaries: list[int], offsets: list[int], /
    ) -> tuple[str, int, int]:
        if type(self).detect is not KeywordGuard.detect:
            return super()._scrub_window(text, start, limit, boundaries, offsets)
        if not offsets:
            offsets.extend([0] * len(self._compiled))
        groups = self._find(text, start, offsets)
        matches = [match for group in groups for match in group]
        safe, end = self._scrub_segment(text, matches, start, limit, boundaries)
        # A match suppressed by another pattern can straddle the cut. Each regex must resume
        # after its own match, with its original left context for anchors and lookbehind.
        for i, group in enumerate(groups):
            skip = max(0, start + offsets[i] - end)
            offsets[i] = next((m.end - end for m in group if m.start < end < m.end), skip)
        return safe, end, max(0, end - self.scrub_window)

    def redact_match(self, match: GuardrailMatch) -> str:  # noqa: ARG002
        return "[REDACTED]"
