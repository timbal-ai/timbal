import asyncio
import io
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

try:
    from typing import override
except ImportError:
    from typing_extensions import override

from ..trace import Trace
from .base import TracingProvider

if TYPE_CHECKING:
    from ...context import RunContext


def _is_windows_lock_contention_error(exc: OSError) -> bool:
    """True when ``msvcrt.locking`` failed because the region is held elsewhere."""
    import errno

    contention_errnos = {errno.EACCES}
    if edeadlock := getattr(errno, "EDEADLOCK", None):
        contention_errnos.add(edeadlock)
    if exc.errno in contention_errnos:
        return True
    return getattr(exc, "winerror", None) == 33  # ERROR_LOCK_VIOLATION


# Cross-platform advisory file lock. fcntl is Unix-only; msvcrt provides the
# equivalent primitive on Windows. _locked takes ownership of an open file and
# closes it on every exit, including failure to acquire the lock.
if sys.platform == "win32":
    import msvcrt
    from contextlib import contextmanager

    @contextmanager
    def _file_lock(fileobj):
        # msvcrt.locking locks `nbytes` from the current file offset. Lock a
        # single byte at offset 0; Windows allows locking past EOF so this
        # works on empty files. LK_LOCK retries ~10x at 1s intervals before
        # raising OSError, so we loop to mimic flock's blocking semantics.
        fileobj.seek(0)
        while True:
            try:
                msvcrt.locking(fileobj.fileno(), msvcrt.LK_LOCK, 1)
                break
            except OSError as exc:
                if not _is_windows_lock_contention_error(exc):
                    raise
                time.sleep(0.05)
        try:
            yield
        finally:
            fileobj.seek(0)
            msvcrt.locking(fileobj.fileno(), msvcrt.LK_UNLCK, 1)

    @contextmanager
    def _locked(file, *, _shared=False):
        # The Windows byte lock is exclusive for both readers and writers.
        with file, _file_lock(file):
            yield file
else:
    import fcntl

    def _locked(file, *, _shared=False):
        # Closing the descriptor releases flock. Concurrent readers can share a lock.
        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_SH if _shared else fcntl.LOCK_EX)
        except BaseException:
            file.close()
            raise
        return file


class JsonlTracingProvider(TracingProvider):
    """JSONL file tracing provider.

    Stores one JSON record per run in a file. Each line has the form::

        {"run_id": "...", "parent_id": "...", "spans": [{...}, ...]}

    Configure via the base-class ``configured()`` method::

        provider = JsonlTracingProvider.configured(path=Path("traces.jsonl"))
        agent = Agent(name="my_agent", model=..., tracing_provider=provider)

    Class-level attributes:

    - ``_path`` (Path | None): output file. Created on first write if absent.
    - ``_lock`` (asyncio.Lock | None): write lock. Initialised lazily per subclass.

    The file is created automatically if it does not exist.
    SDK readers and writers lock the same local file for the duration of a scan or update.
    Use one writer per file. The lock serializes overlapping updates by cooperating processes,
    but a crash during a rewrite can still leave an incomplete file. Use SQLite for durable
    multi-process workloads.

    .. warning::

        **Not suitable for production use.** Every ``_store()`` call reads and
        rewrites the entire file to update the record for a given run_id
        (O(n) in lines). This is fine for local development, debugging, and
        tests, but will degrade with large trace files or high-throughput
        workloads. For production, use ``PlatformTracingProvider`` or implement
        a provider backed by a proper database.

    **Why keep it at all?**

    The human-readable JSON format makes this provider uniquely valuable for
    testing serialization and deserialization correctness. Unlike
    ``InMemoryTracingProvider`` (which stores live Python objects) and
    ``SqliteTracingProvider`` (which stores opaque blobs), every round-trip
    through ``JsonlTracingProvider`` exercises the full ``model_dump()`` →
    ``json.dumps()`` → ``json.loads()`` → ``Trace(spans)`` pipeline. This
    catches bugs that would only surface in production — e.g. non-serialisable
    types in span fields, loss of precision in numeric values, or discrepancies
    between the live ``_memory_dump`` private attribute and its reconstructed
    counterpart after a reload. Use it in tests whenever you want to verify that
    spans survive a real serialization round-trip.

    This is also a reference implementation — a practical starting point for
    building your own provider (OTel, Langfuse, Datadog, etc.). The interface
    is two methods: ``put()`` to persist a completed run, ``get()`` to retrieve
    a parent run's trace for session chaining. Everything else is up to you.
    """

    _path: Path | None = None
    _lock: asyncio.Lock | None = None

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        return cls._lock

    @classmethod
    def _approval_claims_path(cls) -> Path:
        assert cls._path is not None
        return cls._path.with_suffix(cls._path.suffix + ".approval_claims.json")

    @classmethod
    def _approval_claims_lock_path(cls) -> Path:
        assert cls._path is not None
        return cls._path.with_suffix(cls._path.suffix + ".approval_claims.lock")

    @classmethod
    @override
    async def get(cls, run_context: "RunContext") -> Trace | None:
        """Read a parent trace, treating a missing file or an unreadable record as absent."""
        try:
            return cls._read(run_context, strict=False)
        except (OSError, json.JSONDecodeError):
            return None

    @classmethod
    @override
    async def get_strict(cls, run_context: "RunContext") -> Trace | None:
        """Propagate read errors. A malformed line can hide the requested run unless we find it elsewhere."""
        return cls._read(run_context, strict=True)

    @classmethod
    def _read(cls, run_context: "RunContext", *, strict: bool) -> Trace | None:
        if cls._path is None:
            return None
        parent_id = run_context.parent_id
        if parent_id is None:
            return None
        undecodable: json.JSONDecodeError | None = None
        try:
            # Not Path.exists(): it reads a failed stat (a permission error) as "no file".
            # TextIOWrapper already reads in chunks. Skip the second buffer on a sequential scan.
            f = io.TextIOWrapper(io.FileIO(cls._path), encoding="utf-8")
        except FileNotFoundError:
            return None
        with _locked(f, _shared=True):
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    if not strict:
                        raise
                    undecodable = error
                    continue
                if record.get("run_id") == str(parent_id):
                    break
            else:
                if undecodable is not None:
                    raise undecodable
                return None
        return Trace(record["spans"], parent_id=record.get("parent_id"))

    @classmethod
    @override
    async def claim_approval(cls, parent_id: str | None, approval_id: str, run_id: str) -> bool:
        """Claim ``(parent_id, approval_id)`` using a sidecar JSON file.

        JSONL itself stores one record per run, so mutating the parent record
        for a tiny approval-claim row would be awkward and race-prone. A
        sidecar file keeps the trace format unchanged while still giving local
        development and tests a durable cross-process lock (``fcntl`` on Unix,
        ``msvcrt.locking`` on Windows).
        """
        if parent_id is None:
            return True
        return await asyncio.to_thread(cls._claim, parent_id, approval_id, run_id)

    @classmethod
    @override
    def claim_interaction(cls, parent_id: str, interaction_id: str, run_id: str) -> bool:
        return cls._claim(parent_id, f"interaction:{interaction_id}", run_id)

    @classmethod
    def _claim(cls, parent_id: str, approval_id: str, run_id: str) -> bool:
        if cls._path is None:
            raise RuntimeError(
                "JsonlTracingProvider._path is not set. "
                "Use JsonlTracingProvider.configured(path=Path(...)) to create a configured provider."
            )
        claims_path = cls._approval_claims_path()
        lock_path = cls._approval_claims_lock_path()
        claims_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.parent.mkdir(parents=True, exist_ok=True)

        with _locked(lock_path.open("a+", encoding="utf-8")):
            try:
                claims = json.loads(claims_path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                claims = {}

            key = f"{parent_id}:{approval_id}"
            existing = claims.get(key)
            if existing is not None:
                return existing.get("claimed_by_run_id") == run_id

            claims[key] = {
                "parent_id": parent_id,
                "approval_id": approval_id,
                "claimed_by_run_id": run_id,
                "claimed_at": int(time.time() * 1000),
            }
            tmp_path = claims_path.with_suffix(claims_path.suffix + ".tmp")
            tmp_path.write_text(json.dumps(claims, sort_keys=True), encoding="utf-8")
            tmp_path.replace(claims_path)
            return True

    @classmethod
    @override
    async def _store(cls, run_context: "RunContext") -> None:
        """Insert or replace the run snapshot under one file lock.

        Raises:
            RuntimeError: If ``_path`` has not been set via ``configured()``.
        """
        if cls._path is None:
            raise RuntimeError(
                "JsonlTracingProvider._path is not set. "
                "Use JsonlTracingProvider.configured(path=Path(...)) to create a configured provider."
            )
        run_id = str(run_context.id)
        new_record = {
            "run_id": run_id,
            "parent_id": str(run_context.parent_id) if run_context.parent_id else None,
            "spans": run_context._trace.model_dump(),
        }
        new_line = json.dumps(new_record, default=str) + "\n"
        async with cls._get_lock():
            # Keep the same inode from open through flush. A second writer may already have it
            # open, waiting for the lock. Replacing the path would let it write to an old copy.
            with _locked(cls._path.open("a+", encoding="utf-8", buffering=1024)) as file:
                file.seek(0)
                lines = file.read().splitlines(keepends=True)
                for i, line in enumerate(lines):
                    try:
                        if json.loads(line).get("run_id") == run_id:
                            lines[i] = new_line
                            new_line = "".join(lines)
                            file.truncate(0)
                            break
                    except json.JSONDecodeError:
                        continue
                file.write(new_line)
                file.flush()  # Publish before unlocking, including on an append.
