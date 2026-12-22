"""Experimental scheduling and timestamps for disposable benchmark workers only."""

import asyncio
import contextlib
import time
from collections import defaultdict
from itertools import pairwise

ADAPTIVE_THRESHOLD_S = 0.5


class Window:
    """Experimental admission before dispatch. Never merge, drop or acknowledge a queued body."""

    def __init__(self, limit, mode):
        self.limit = limit
        self.mode = mode
        self.active = 0
        self.pending = {}

    @contextlib.asynccontextmanager
    async def slot(self, ctx, first, previous_s=0.0):
        bypass = first and self.mode in ("protected", "terminal")
        if self.mode == "adaptive":
            # Use only the previous completed HTTP request. Time in this queue
            # must not turn a fast peer into a slow peer for the next snapshot.
            bypass = first or previous_s <= ADAPTIVE_THRESHOLD_S
        if self.mode == "terminal" and not bypass:
            # Keep every intermediate checkpoint out of the wait queue.
            root = ctx.root_span()
            bypass = root is None or root.t1 is None
        if not bypass and self.active >= self.limit:
            waiter = asyncio.get_running_loop().create_future()
            self.pending[waiter] = ctx
            try:
                await waiter
            except BaseException:
                if self.pending.pop(waiter, None) is None:
                    self.release()
                raise
        else:
            self.active += 1
        try:
            yield
        finally:
            self.release()

    def release(self):
        if self.active > self.limit:
            self.active -= 1
            return
        while self.pending:
            waiter = next(iter(self.pending))
            if self.mode != "fifo":
                for key, ctx in self.pending.items():
                    root = ctx.root_span()
                    status = root.status if root is not None else None
                    code = status.get("code") if isinstance(status, dict) else getattr(status, "code", None)
                    if code == "cancelled":
                        waiter = key
                        break
            self.pending.pop(waiter)
            if not waiter.done():
                waiter.set_result(None)
                return
        self.active -= 1


class AckProbe:
    """Follow actual terminal barriers and their final HTTP/1.1 request."""

    def __init__(self, mode, limit):
        from timbal.state.tracing import uploads
        from timbal.state.tracing.providers import platform

        self.window = Window(limit, mode)
        self.starts = {}
        self.history = defaultdict(list)
        original = uploads.write_through

        async def marked(run_context, *args, **kwargs):
            if platform._ended(run_context):
                self.starts.setdefault(run_context.id, time.monotonic())
            return await original(run_context, *args, **kwargs)

        uploads.write_through = marked

    async def patch(self, send, client, method, url, **kwargs):
        from timbal.state import get_run_context

        context = get_run_context()
        log = {"ready": time.monotonic()}
        prior = self.history[context.id]
        previous_s = prior[-1]["ack"] - prior[-1]["start"] if prior and "ack" in prior[-1] else 0
        prior.append(log)

        async def observe(name, _info):
            if name == "http11.send_request_headers.started":
                log["headers"] = time.monotonic()
            elif name == "http11.send_request_body.complete":
                log["body"] = time.monotonic()
            elif name == "http11.receive_response_headers.complete":
                log["reply"] = time.monotonic()

        kwargs.setdefault("extensions", {})["trace"] = observe
        async with self.window.slot(context, len(prior) == 1, previous_s):
            log["start"] = time.monotonic()
            response = await send(client, method, url, **kwargs)
            log["ack"] = time.monotonic()
            return response

    def reset(self):
        assert not self.window.active and not self.window.pending
        self.history.clear()
        self.starts.clear()

    def sample(self, ids):
        return {"ack_steps": [[self.starts[k], self.history[k]] for k in ids]}


def intervals(record, begin, end, stop):
    barrier, logs = record
    if not logs or any("ack" not in request for request in logs):
        raise ValueError("Missing or interrupted PATCH. Acknowledgement timings require a clean trial.")
    final = logs[-1]
    prior = logs[-2]["ack"] if len(logs) > 1 else 0
    assert (
        barrier
        <= final["ready"]
        <= final["start"]
        <= final["headers"]
        <= final["body"]
        <= final["reply"]
        <= final["ack"]
        <= end
    )
    assert all(prev["ack"] <= cur["ready"] for prev, cur in pairwise(logs))
    values = dict(first_ack=logs[0]["ack"] - begin, terminal=final["ack"] - barrier)
    if stop is not None:
        assert stop <= barrier
        values.update(
            to_barrier=barrier - stop,
            previous=max(0, prior - barrier),
            prepare=final["ready"] - max(prior, barrier),
            queued=final["start"] - final["ready"],
            headers=final["headers"] - final["start"],
            body=final["body"] - final["headers"],
            reply=final["reply"] - final["body"],
            finish=end - final["reply"],
        )
        assert abs(sum(v for k, v in values.items() if k not in ("first_ack", "terminal")) - (end - stop)) < 1e-5
    return values


def first_text_overlap(results, histories, *, ready, sent):
    """Bound when the adaptive policy can delay any request, ignoring occupancy."""
    eligible = [
        cur[ready]
        for logs in histories
        for prev, cur in pairwise(logs)
        if prev["ack"] - prev[sent] > ADAPTIVE_THRESHOLD_S
    ]
    firsts = [r["first_at"] for r in results]
    if not eligible:
        return {"eligible": 0, "firsts_after_eligible": 0, "margin_ms": None}
    earliest = min(eligible)
    return {
        "eligible": len(eligible),
        "firsts_after_eligible": sum(t >= earliest for t in firsts),
        "margin_ms": round((earliest - max(firsts)) * 1000, 3),
    }
