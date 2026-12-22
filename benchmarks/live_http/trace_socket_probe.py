"""Diagnostic hooks for httpcore 1.0.9 in the disposable history benchmark worker."""

import time
from collections import Counter


def install():
    from httpcore._async.connection_pool import AsyncConnectionPool
    from httpcore._async.http11 import AsyncHTTP11Connection

    counts = Counter()
    send = AsyncHTTP11Connection.handle_async_request
    close = AsyncHTTP11Connection.aclose
    retire = AsyncConnectionPool.aclose

    async def on_send(connection, request):
        if request.method != b"PATCH":
            return await send(connection, request)
        connection._trace_probe = True
        expiry = connection._expire_at
        ttl = connection._keepalive_expiry
        t = time.monotonic()
        response = await send(connection, request)
        if expiry is None:
            counts["new"] += 1
        else:
            counts["reused"] += 1
            age = t - (expiry - ttl)
            if age >= 5:
                counts["reused_after_5s"] += 1
            counts["longest_idle_reuse_ms"] = max(counts["longest_idle_reuse_ms"], round(age * 1000))
        return response

    async def on_retire(pool):
        for outer in pool.connections:
            inner = getattr(outer, "_connection", None)
            if getattr(inner, "_trace_probe", False):
                inner._trace_retiring = True
        return await retire(pool)

    async def on_close(connection):
        if getattr(connection, "_trace_probe", False) and not connection.is_closed():
            if getattr(connection, "_trace_retiring", False):
                counts["pool_retired"] += 1
            elif connection.is_idle():
                deadline = connection._expire_at
                expired = deadline is not None and time.monotonic() > deadline
                readable = connection._network_stream.get_extra_info("is_readable")
                if expired:
                    counts["expired_readable" if readable else "expired"] += 1
                else:
                    counts["readable" if readable else "other_idle"] += 1
            else:
                counts["active_close"] += 1
        return await close(connection)

    AsyncHTTP11Connection.handle_async_request = on_send
    AsyncHTTP11Connection.aclose = on_close
    AsyncConnectionPool.aclose = on_retire

    def sample():
        snapshot = dict(counts)
        counts.clear()
        return snapshot

    return sample


def summarize(trial):
    """Check that the probe accounts for all connections in a drained HTTP/1.1 trial."""
    if not trial.get("trace_socket_profile"):
        raise ValueError("Run stress_history.py with --trace-socket-profile")
    totals = Counter()
    open_sockets = 0
    longest = 0
    for wave in [*trial["waves"], trial["idle"]]:
        trace = wave["trace"]
        counts = Counter(trace["sockets"])
        longest = max(longest, counts.pop("longest_idle_reuse_ms", 0))
        totals.update(counts)
        closed = ("expired", "expired_readable", "readable", "other_idle", "active_close", "pool_retired")
        open_sockets += counts["new"] - sum(counts[k] for k in closed)
        if (
            counts["new"] != trace["counts"].get("connect", 0)
            or counts["new"] + counts["reused"] != trace["counts"].get("applied", 0)
            or open_sockets != trace["connections"]
        ):
            raise ValueError(
                f"Trace accounting mismatch on turn {wave.get('turn', 'idle')}. Check retries and protocol."
            )
    return dict(
        totals,
        longest_idle_reuse_ms=longest,
        after_first_turn=totals["new"] - trial["waves"][0]["trace"]["sockets"]["new"],
        open_after_idle=open_sockets,
        reuse_pct=round(100 * totals["reused"] / (totals["new"] + totals["reused"]), 2),
    )


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.trials:
        print(path.name, json.dumps(summarize(json.loads(path.read_text()))))  # noqa: T201
