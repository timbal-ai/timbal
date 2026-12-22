"""Lossless local representation of a full trace with repeated message prefixes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# Only used to split locally encoded metadata. A collision makes us use ordinary encoding.
_SLOT = "__timbal_history_prefix__"
_QUOTED_SLOT = b'"__timbal_history_prefix__"'


class HistorySnapshot:
    """Immutable bytes only. No live spans, references to other runs or special JSON on the wire."""

    __slots__ = ("parts", "size")

    def __init__(self, fragments: list[bytes], history: bytes, stops: list[int]) -> None:
        view = memoryview(history)
        parts: list[bytes | memoryview] = [fragments[0]]
        for stop, suffix in zip(stops, fragments[1:], strict=True):
            parts.extend((view[:stop], b"]", suffix))
        self.parts = tuple(parts)
        self.size = sum(map(len, fragments)) + len(history)

    def __len__(self) -> int:
        return self.size

    def expand(self) -> bytes:
        return b"".join(self.parts)


def snapshot(payload: dict[str, Any], encode: Callable[[Any], bytes]) -> HistorySnapshot | None:
    """Encode the root memory once if child model inputs share its actual message dumps.

    Use identity within this already rendered storage view. Equality could conflate 1 with True,
    reordered keys or -0.0 with 0.0. Changed, shortened by compaction, redacted and independent
    requests are always encoded in full unless their exact objects still form a prefix.
    """
    trace = payload["trace"]
    if not trace or trace[0].get("parent_call_id") is not None:
        return None
    root = trace[0]
    memory = root.get("memory")
    if type(memory) is not list or not memory:
        return None
    spans = trace.copy()
    lengths = [len(memory)]
    for index, span in enumerate(trace):
        if not index or span.get("parent_call_id") != root.get("call_id"):
            continue
        inputs = span.get("input")
        if type(inputs) is not dict:
            continue
        messages = inputs.get("messages")
        if type(messages) is not list or not 0 < len(messages) <= len(memory):
            continue
        if not all(a is b for a, b in zip(messages, memory, strict=False)):
            continue
        lengths.append(len(messages))
        spans[index] = {**span, "input": {**inputs, "messages": _SLOT}}
    if len(lengths) == 1:
        return None

    spans[0] = {**root, "memory": _SLOT}
    metadata = encode({**payload, "trace": spans})
    fragments = metadata.split(_QUOTED_SLOT, len(lengths) + 1)
    if len(fragments) != len(lengths) + 1:
        return None  # The same literal in a key, tool result or other unmodified field.
    # Split the memory array only at the lengths we actually need. Each segment uses the same
    # compact JSON encoder as the original body. Keep one opening bracket and add ']' on expansion.
    chunks = []
    offsets = {}
    start = size = 0
    for end in sorted(set(lengths)):
        chunk = encode(memory[start:end])
        chunks.append(chunk[:-1] if not start else b"," + chunk[1:-1])
        size += len(chunk) - 1
        offsets[end] = size
        start = end
    return HistorySnapshot(fragments, b"".join(chunks), [offsets[n] for n in lengths])
