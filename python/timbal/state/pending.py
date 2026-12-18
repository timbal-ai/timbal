"""Persist the identity of a waiting batch across questions asked before replay.

Each agent stamps its own record. A setup pause replaces the root span but does not produce
child spans for the original cards. Preserve their claim keys without retaining the trace,
tool arguments or answers. A new batch always starts from its own cards.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tracing.span import Span
    from .tracing.trace import Trace


def approval_digest(value: object) -> str:
    """Bind the full input without publishing an offline guessing oracle when a shared key is configured."""
    data = json.dumps(value, sort_keys=True, default=str).encode()
    secret = os.getenv("TIMBAL_APPROVAL_SIGNING_KEY")
    if secret is None:
        return hashlib.sha256(data).hexdigest()
    if not secret.strip():
        raise ValueError("TIMBAL_APPROVAL_SIGNING_KEY must not be blank.")
    return hmac.digest(secret.encode(), data, "sha256").hex()


def record_of(span: Span) -> dict | None:
    """An application's metadata can include the same key. Only the span's own stamp counts."""
    record = (span.metadata or {}).get("paused_calls")
    return record if isinstance(record, dict) and record.get("call_id") == span.call_id else None


def waiting_metadata(span: Span, reason: str, field: str) -> dict | None:
    """A pending approval or suspension. Stored traces may hold the status as a dict."""
    status = span.status
    if isinstance(status, dict):
        code, why = status.get("code"), status.get("reason")
    else:
        code, why = getattr(status, "code", None), getattr(status, "reason", None)
    if code != "cancelled" or why != reason:
        return None
    data = (span.metadata or {}).get(field)
    return data if isinstance(data, dict) and data.get("id") else None


def approval_key(card: dict, run_id: str) -> tuple[str, str | None, str, str]:
    key = card["id"]
    return key, card.get("tool_call_id"), str(card.get("pending_since") or run_id), card.get("claim_id") or key


def approvals(trace: Trace | None, run_id: str) -> dict[tuple[str, str | None], tuple[str, str]]:
    """Use a strict trace read for the original claim, including reissued gates."""
    if not trace:
        return {}
    root = trace.get(trace._root_call_id)
    record = record_of(root) if root is not None else None
    claims = {(key, call): (owner, claim) for key, call, owner, claim in (record or {}).get("approvals", ())}
    for span in trace.data.values():
        if card := waiting_metadata(span, "approval_required", "approval"):
            key, call, owner, claim = approval_key(card, run_id)
            claims[key, call] = owner, claim
    return claims


@dataclass(slots=True)
class PendingBatch:
    """A small projection from the session read. Build a new record only on a second pause."""

    parent_id: str
    path: str
    record: dict
    delivery: dict
    approvals: list[tuple[str, str | None, str, str]]
    gated_questions: dict[tuple[str, str | None], str] | None = None

    @classmethod
    def from_root(cls, root: Span, parent_id: str, record: dict) -> PendingBatch:
        metadata = root.metadata
        delivery = {key: metadata[key] for key in ("end_turn", "silent") if metadata.get(key)}
        sent = metadata.get("sent_before_pause", 0) + len(metadata.get("messages_sent") or ())
        if sent:
            delivery["sent_before_pause"] = sent
        return cls(parent_id, root.path, record, delivery, list(record.get("approvals", ())))

    def publish(self, span: Span, questions: dict | None) -> None:
        """Setup questions belong to this run alone. Preserve only the waiting tools' claims."""
        if self.path != span.path or record_of(span) is not None:
            return
        waiting = self.record.get("waiting_on") or {}
        cards = {key for group in waiting.values() for key in group} if isinstance(waiting, dict) else set(waiting)
        carried = {**self.record, "call_id": span.call_id, "source_run": self.record.get("source_run", self.parent_id)}
        if self.approvals:
            carried["approvals"] = [row for row in self.approvals if row[0] in cards]
        if self.gated_questions:
            # The same call may have stopped at either its gate or the question behind it.
            carried["gated_questions"] = [
                [gate, call, question]
                for (gate, call), question in self.gated_questions.items()
                if gate in cards or question in cards
            ]
            cards.update(row[2] for row in carried["gated_questions"])
        if questions is None:
            carried["questions"] = None
        elif questions:
            carried["questions"] = {key: origin for key, origin in questions.items() if key in cards}
        span.metadata["paused_calls"] = carried
        span.metadata.update(self.delivery)
