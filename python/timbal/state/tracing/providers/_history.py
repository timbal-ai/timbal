"""Lossless local representation of a full trace with repeated message prefixes."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

# Only used to split locally encoded metadata. A collision makes us use ordinary encoding.
_SLOT = "__timbal_history_prefix__"
_QUOTED_SLOT = b'"__timbal_history_prefix__"'


def _copy_json(value: Any) -> Any:
    """Copy only mutable containers in an already decoded JSON tree."""
    if type(value) is dict:
        return {key: _copy_json(item) for key, item in value.items()}
    if type(value) is list:
        return [_copy_json(item) for item in value]
    return value


class HistorySnapshot:
    """One frozen root history, with byte offsets for uploads and message counts for cache reads."""

    __slots__ = ("_fragments", "_history", "_prefixes", "size", "wire_size")

    def __init__(self, fragments: list[bytes], history: bytes, prefixes: list[tuple[int, int, int]]) -> None:
        self._fragments = tuple(fragments)
        self._history = history
        self._prefixes = tuple(prefixes)
        self.size = sum(map(len, fragments)) + len(history)
        self.wire_size = self.size + sum(stop + 1 for _, _, stop in prefixes)

    def __len__(self) -> int:
        return self.size

    def expand(self) -> bytes:
        """Reproduce the exact complete trace for the remote store."""
        parts: list[bytes | memoryview] = [self._fragments[0], self._history, self._fragments[1]]
        view = memoryview(self._history)
        for (_, _, stop), suffix in zip(self._prefixes, self._fragments[2:], strict=True):
            parts.extend((view[:stop], b"]", suffix))
        return b"".join(parts)

    def decode(self) -> dict[str, Any]:
        """Parse the shared bytes once. Each model request still owns every mutable container."""
        # For short messages the C decoder is faster than cloning many small
        # containers in Python. Count only the repeated bytes and messages.
        repeated = self.wire_size - self.size
        if repeated < 8192 or repeated < 512 * sum(count for _, count, _ in self._prefixes):
            return json.loads(self.expand())

        stored = json.loads(b"null".join(self._fragments))
        trace = stored["trace"]
        memory = trace[0]["memory"] = json.loads(self._history)
        try:
            for index, count, _ in self._prefixes:
                trace[index]["input"]["messages"] = _copy_json(memory[:count])
        except RecursionError:
            # Nested tool arguments can exceed Python's recursion limit sooner
            # than json.loads, particularly with comprehensions on Python 3.11.
            return json.loads(self.expand())
        return stored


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
    prefixes = []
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
        prefixes.append((index, len(messages)))
        spans[index] = {**span, "input": {**inputs, "messages": _SLOT}}
    if not prefixes:
        return None

    spans[0] = {**root, "memory": _SLOT}
    metadata = encode({**payload, "trace": spans})
    fragments = metadata.split(_QUOTED_SLOT, len(prefixes) + 2)
    if len(fragments) != len(prefixes) + 2:
        return None  # The same literal in a key, tool result or other unmodified field.
    # Split the memory array only at the lengths we actually need. Each segment uses the same
    # compact JSON encoder as the original body. Keep one opening bracket and add ']' on expansion.
    chunks = []
    offsets = {}
    start = size = 0
    lengths = {count for _, count in prefixes}
    lengths.add(len(memory))
    for end in sorted(lengths):
        chunk = encode(memory[start:end])
        chunks.append(chunk[:-1] if not start else b"," + chunk[1:-1])
        size += len(chunk) - 1
        offsets[end] = size
        start = end
    chunks.append(b"]")
    return HistorySnapshot(fragments, b"".join(chunks), [(index, n, offsets[n]) for index, n in prefixes])
