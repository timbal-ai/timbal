from threading import Lock
from typing import TYPE_CHECKING

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from ..trace import Trace
from .base import TracingProvider

if TYPE_CHECKING:
    from ...context import RunContext


class InMemoryTracingProvider(TracingProvider):
    """In-memory tracing provider using a process-local dictionary.

    The default provider when no platform credentials are configured.
    Traces are stored in ``cls._storage`` (a plain dict keyed by run_id),
    which makes it fast and zero-dependency — ideal for tests, local
    development, and short-lived scripts. Approval and interaction claims live in the
    same process and last for the lifetime of the provider.

    .. warning::

        **Not suitable for production use.** Storage lives in process memory
        and is lost on restart. It also grows unboundedly — there is no
        eviction or size limit. For production, use ``PlatformTracingProvider``
        or implement a provider backed by a proper database.
    """

    # Class-level storage: run_id -> Trace
    _storage: dict[str, Trace] = {}

    # Claims must survive a later snapshot replacing the trace, including a redacted copy.
    _approval_claims: dict[tuple[str, str], str] = {}
    _claim_lock = Lock()

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # Configuring exporters etc. shares the store and its claims. A fresh store starts empty.
        if "_storage" in cls.__dict__:
            cls._approval_claims = {}

    durable = False  # process-local: a restart leaves nothing to read
    # Stored in the step that asks (the live trace, or its redacted copy): nothing lands late. With exporters attached
    # its saves are queued all the same (TracingProvider.overlapping_saves).
    overlapping_saves = True

    @classmethod
    @override
    async def get(cls, run_context: "RunContext") -> Trace | None:
        """See base class."""
        return cls._storage.get(run_context.parent_id)

    @classmethod
    @override
    async def claim_approval(cls, parent_id: str | None, approval_id: str, run_id: str) -> bool:
        """One winning run per gate within this process, even across event loops in different threads."""
        if parent_id is None:
            return True
        return cls._claim(parent_id, approval_id, run_id)

    @classmethod
    @override
    def claim_interaction(cls, parent_id: str, interaction_id: str, run_id: str) -> bool:
        return cls._claim(parent_id, f"interaction:{interaction_id}", run_id)

    @classmethod
    def _claim(cls, parent_id: str, approval_id: str, run_id: str) -> bool:
        with cls._claim_lock:
            return cls._approval_claims.setdefault((parent_id, approval_id), run_id) == run_id

    @classmethod
    @override
    async def _store(cls, run_context: "RunContext") -> None:
        """See base class."""
        run_context._trace.parent_id = run_context.parent_id
        cls._storage[run_context.id] = run_context._trace
