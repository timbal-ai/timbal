from pydantic import BaseModel, ConfigDict, Field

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
    # The single-call trace on which each selected parallel check already passed.
    matched: dict[int, Trace] = Field(default_factory=dict, exclude=True)
