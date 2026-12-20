from functools import cached_property

from pydantic import BaseModel, ConfigDict, Field

from ...state.tracing.span import Span
from ...state.tracing.trace import Trace


class ValidationContext(BaseModel):
    """Context passed to all validators in an eval.

    Attributes:
        trace: The full execution trace being validated.
        cursor: Position in trace for sequential validation.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    trace: Trace
    cursor: int = 0
    # The call subtree on which each selected parallel check already passed.
    matched: dict[int, Trace] = Field(default_factory=dict, exclude=True)

    @cached_property
    def _children(self) -> dict[str, list[Span]]:
        """Index once per trace, preserving sibling order even if a child precedes its parent."""
        children: dict[str, list[Span]] = {}
        for span in self.trace.data.values():
            if span.parent_call_id is not None:
                children.setdefault(span.parent_call_id, []).append(span)
        return children

    def subtree(self, root: Span) -> Trace:
        """Limit checks to this call and its descendants, including for repeated paths."""
        trace = Trace()
        trace[root.call_id] = root
        children = self._children
        if root.call_id not in children:
            return trace

        pending = children[root.call_id].copy()
        for span in pending:
            if span.call_id not in trace:
                trace[span.call_id] = span
                pending.extend(children.get(span.call_id, ()))
        return trace
