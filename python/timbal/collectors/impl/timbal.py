from typing import Any, get_args

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

import structlog

from ...errors import _STOP_REASONS
from ...types.events import Event
from ...types.events.approval import ApprovalEvent as TimbalApprovalEvent
from ...types.events.base import BaseEvent as TimbalBaseEvent
from ...types.events.delta import DeltaEvent as TimbalDeltaEvent
from ...types.events.interaction import InteractionEvent as TimbalInteractionEvent
from ...types.events.output import OutputEvent as TimbalOutputEvent
from ...types.events.start import StartEvent as TimbalStartEvent
from .. import register_collector
from ..base import BaseCollector

logger = structlog.get_logger("timbal.collectors.impl.timbal")


@register_collector
class TimbalCollector(BaseCollector):
    """Collector for Timbal events."""

    # These event types pass through process() synchronously.
    _sync_types = get_args(Event)

    # Workflow events pass through both the handler and the public collector.
    # Only a pause needs lists. Each collector owns all the cards its siblings emitted.
    _output_event: TimbalOutputEvent | None = None
    _pending_approvals: list[dict[str, Any]] | None = None
    _pending_interactions: list[dict[str, Any]] | None = None

    @classmethod
    @override
    def can_handle(cls, event: Any) -> bool:
        return isinstance(event, TimbalBaseEvent)

    @override
    def process(self, event: TimbalBaseEvent) -> TimbalBaseEvent | None:
        """Processes Timbal events."""
        if isinstance(event, TimbalStartEvent):
            return event
        elif isinstance(event, TimbalDeltaEvent):
            return event
        elif isinstance(event, TimbalApprovalEvent):
            if self._pending_approvals is None:
                self._pending_approvals = []
            self._pending_approvals.append({
                "approval_id": event.approval_id,
                "runnable_path": event.runnable_path,
                "runnable_name": event.runnable_name,
                "runnable_type": event.runnable_type,
                "tool_call_id": event.tool_call_id,
                "input": event.input,
                "input_schema": event.input_schema,
                "prompt": event.prompt,
                "description": event.description,
                "kind": event.kind,
                "ui": event.ui,
                "grant_key": event.grant_key,
                "grantable": event.grantable,
                "metadata": event.metadata,
                "t0": event.t0,
                "call_id": event.call_id,
                "parent_call_id": event.parent_call_id,
            })
            return event
        elif isinstance(event, TimbalInteractionEvent):
            if self._pending_interactions is None:
                self._pending_interactions = []
            self._pending_interactions.append({
                "interaction_id": event.interaction_id,
                "kind": event.kind,
                "runnable_path": event.runnable_path,
                "runnable_name": event.runnable_name,
                "runnable_type": event.runnable_type,
                "tool_call_id": event.tool_call_id,
                "payload": event.payload,
                "response_schema": event.response_schema,
                "t0": event.t0,
                "call_id": event.call_id,
                "parent_call_id": event.parent_call_id,
            })
            return event
        elif isinstance(event, TimbalOutputEvent):
            self._output_event = event
            return event
        elif isinstance(event, TimbalBaseEvent):
            return event
        else:
            logger.warning("Unknown Timbal event type", event_type=type(event), event=event)

    @override
    def result(self) -> Any:
        """Returns the final OutputEvent enriched with pending gates.

        When concurrent runnables pause, the OutputEvent only references the
        *first* one through ``status``/``output``. We attach the full lists
        under ``metadata['pending_approvals']`` and
        ``metadata['pending_interactions']`` so consumers driving the resume
        loop can see every gate/suspension from one ``.collect()`` call.
        """
        if self._output_event is not None and (self._pending_approvals or self._pending_interactions):
            status = self._output_event.status
            if status.code == "cancelled" and status.reason in _STOP_REASONS:
                return self._output_event
            extra: dict[str, Any] = {}
            if self._pending_approvals:
                extra["pending_approvals"] = list(self._pending_approvals)
            if self._pending_interactions:
                extra["pending_interactions"] = list(self._pending_interactions)
            self._output_event.metadata = {**(self._output_event.metadata or {}), **extra}
        return self._output_event
