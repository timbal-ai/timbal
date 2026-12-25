from __future__ import annotations

from typing import Any, ClassVar

from pydantic import ConfigDict, TypeAdapter
from typing_extensions import TypedDict

from ..base import BaseCollector


class WireFields(TypedDict):
    """Validate consumed fields without stripping provider extensions."""

    __pydantic_config__ = ConfigDict(strict=True, extra="allow", hide_input_in_errors=True)


class _Fields(dict):
    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        # Keep the collectors' SDK attribute access. Only wrap nested objects
        # that a collector actually reads (completed responses can be large).
        try:
            value = self[name]
        except KeyError:
            raise AttributeError(name) from None
        if type(value) is dict:
            self[name] = value = _Fields(value)
        elif isinstance(value, list) and value and type(value[0]) is dict:
            self[name] = value = [_Fields(v) if type(v) is dict else v for v in value]
        return value


class ProviderEvent(_Fields):
    """Native events carry their collector. SDK streams use registry detection."""

    __slots__ = ()
    collector: ClassVar[type[BaseCollector]]
    decoder: ClassVar[TypeAdapter]
    read_after_finish = False

    @classmethod
    def decode(cls, event: dict, kind: str) -> tuple[ProviderEvent | None, bool]:
        """Return the event to forward and whether this ends the stream."""
        raise NotImplementedError
