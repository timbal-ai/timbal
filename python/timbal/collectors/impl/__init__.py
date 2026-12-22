from typing import Any


class ProviderEvent(dict):
    """JSON object from a provider stream, with attribute access for the collectors."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None
