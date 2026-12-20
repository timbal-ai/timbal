"""Shared span-timing helpers for seq! and parallel! validators."""

from ...state.tracing.span import Span


def get_span_name(span_path: str) -> str:
    """Extract the span name from a full path."""
    return span_path.rsplit(".", 1)[-1] if "." in span_path else span_path


def spans_overlap(span_a: Span, span_b: Span, tolerance_ms: int = 0) -> bool:
    """Check if two spans have overlapping time ranges.

    Two spans overlap if they share any point in time (within tolerance).
    Using <= to handle edge case where spans have identical start/end times.
    If either span hasn't completed, a large value is used for its end time.
    """
    t1_a = span_a.t1 if span_a.t1 is not None else float("inf")
    t1_b = span_b.t1 if span_b.t1 is not None else float("inf")
    return span_a.t0 <= t1_b + tolerance_ms and span_b.t0 <= t1_a + tolerance_ms


def validate_parallel_spans(spans: list[Span], tolerance_ms: int = 0, *, label: str = "") -> tuple[bool, str]:
    """Check if all spans ran in parallel (all pairs overlap).

    *label* is inserted into the error message after the span names (e.g.
    ``" in parallel!"`` for seq!'s nested parallel patterns).

    Returns:
        Tuple of (all_parallel, error_message)
    """
    if len(spans) < 2:
        return True, ""

    # All intervals overlap exactly when the latest start is within the earliest end plus tolerance.
    earliest = latest = spans[0]
    for span in spans:
        if span.t0 > latest.t0:
            latest = span
        if span.t1 is not None and (earliest.t1 is None or span.t1 < earliest.t1):
            earliest = span
    if spans_overlap(earliest, latest, tolerance_ms):
        return True, ""
    first, last = get_span_name(earliest.path), get_span_name(latest.path)
    return False, (
        f"spans '{first}' and '{last}'{label} did not run in parallel. "
        f"'{first}': {earliest.t0}-{earliest.t1}, "
        f"'{last}': {latest.t0}-{latest.t1 if latest.t1 is not None else 'running'}"
    )
