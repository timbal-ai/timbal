from typing import Any


class TimbalError(Exception):
    """Base class for all Timbal errors."""


class APIKeyNotFoundError(TimbalError):
    """Error raised when an API key is not found."""


class CredentialNotAvailable(APIKeyNotFoundError, ValueError):
    """Raised when a tool credential can't be resolved from any source.

    Subclasses ValueError for backward compat with tool code/tests. Carries
    structured fields (provider_name, missing, env_vars) so callers (e.g. a
    remote service-account executor) can react without parsing the message.
    """

    def __init__(
        self,
        provider_name: str,
        *,
        missing: list[str] | None = None,
        env_vars: list[str] | None = None,
        message: str | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.missing = list(missing or [])
        self.env_vars = list(env_vars or [])
        super().__init__(message or self._default_message())

    def _default_message(self) -> str:
        parts = [f"{self.provider_name} credentials not found."]
        if self.missing:
            parts.append(f"Missing: {', '.join(self.missing)}.")
        hints = ["pass them on the tool", "configure an Integration"]
        if self.env_vars:
            hints.append(f"set the {', '.join(self.env_vars)} environment variable(s)")
        parts.append("To fix: " + ", or ".join(hints) + ".")
        return " ".join(parts)


class MaxIterExceeded(TimbalError):
    """Raised when an agent with ``on_max_iter="error"`` exhausts ``max_iter`` without a final answer."""

    def __init__(self, max_iter: int) -> None:
        super().__init__(
            f"Agent exhausted its iteration budget (max_iter={max_iter}) without producing a final answer."
        )
        self.max_iter = max_iter


class RunTimeout(TimbalError, TimeoutError):
    """Raised when a runnable exceeds its own ``timeout`` (wall-clock seconds).

    Distinct from a ``TimeoutError`` raised *inside* a handler (an HTTP read,
    an ``asyncio.wait_for``), which stays an ordinary error.
    """

    def __init__(self, path: str, timeout: float) -> None:
        super().__init__(f"{path} timed out after {timeout:g}s")
        self.path = path
        self.timeout = timeout


class ModelStreamStalled(TimbalError, TimeoutError):
    """A model stream sent nothing for ``idle_timeout`` seconds (``Agent.stream_idle_timeout``).

    Retried like a timeout while the stream has produced nothing; once it has,
    the call fails instead, since a fresh attempt would repeat what was sent.
    """

    def __init__(self, idle_timeout: float, *, after_output: bool = False) -> None:
        when = "after it started answering" if after_output else "before its first chunk"
        super().__init__(f"The model stream sent nothing for {idle_timeout:g}s {when}.")
        self.idle_timeout = idle_timeout
        self.after_output = after_output


class ModelOutputTruncated(TimbalError):
    """The model's final answer hit its output limit before any visible text.

    Reasoning models can spend the whole ``max_tokens`` budget thinking. The
    agent retries once with a larger budget before raising this.
    """

    def __init__(self, max_tokens: int | None) -> None:
        budget = f"max_tokens={max_tokens}" if max_tokens else "the provider's default limit"
        super().__init__(
            f"The model used its whole output budget ({budget}) before writing a reply, "
            "most likely on reasoning. Raise max_tokens or lower the reasoning effort."
        )
        self.max_tokens = max_tokens


class EarlyExit(TimbalError):
    """Error raised when an early exit is requested.

    Args:
        message: Optional message describing the early exit reason.
        propagate: If True, the early exit propagates to parent orchestrators.
                   If False, it only exits the current runnable. Defaults to True.
    """

    def __init__(self, message: str = "", propagate: bool = True):
        super().__init__(message)
        self.message = message
        self.propagate = propagate


class EvalError(TimbalError):
    """Error raised when an eval test fails."""


class FileStateError(TimbalError):
    """Base exception for file state tracking errors."""


class FileModifiedError(FileStateError):
    """File changed since last read."""


class FileNotReadError(FileStateError):
    """File must be read before editing."""


class InterruptError(TimbalError):
    """Error raised when an interrupt is requested.

    Args:
        call_id: The ID of the call that was interrupted.
        output: Optional partial output collected before interruption.
        message: Optional message describing the interruption reason.
    """

    def __init__(self, call_id: str, output: Any = None, message: str = "") -> None:
        super().__init__(message)
        self.call_id = call_id
        self.output = output
        self.message = message


class PauseRequired(TimbalError):
    """Internal signal used to propagate a paused child run up the call stack.

    One rail for both pause kinds: an approval gate (reason
    ``approval_required``/``approval_denied``) and a ``suspend()`` call (reason
    ``input_required``). Lets an agent/workflow stop its loop and bubble the
    child's paused ``OutputEvent`` up to the top-level run, which then persists
    for resume. The carried ``output_event.status.reason`` is the only thing
    that distinguishes the kinds — handling is identical.
    """

    def __init__(self, output_event: Any) -> None:
        super().__init__("Paused")
        self.output_event = output_event


class Suspend(TimbalError):
    """Control-flow signal raised by ``suspend()`` from inside a handler.

    Pauses the run and surfaces ``payload`` to the caller (rendered as an
    ``InteractionEvent``). On resume — same ``parent_id`` plus a ``resume`` map
    carrying ``{suspension_id: value}`` — the handler re-executes from the top
    and ``suspend()`` returns the supplied value instead of raising.

    This is the general form of the approval gate: approval resumes with a
    ``bool``, ``suspend`` resumes with an arbitrary value.
    """

    def __init__(
        self,
        suspension_id: str,
        payload: dict[str, Any],
        kind: str = "suspend",
        response_schema: dict[str, Any] | None = None,
    ) -> None:
        super().__init__("Suspended")
        self.suspension_id = suspension_id
        self.payload = payload
        self.kind = kind
        self.response_schema = response_schema


class ApprovalStateUnreadable(TimbalError):
    """The run being continued could not be read, so it is not known which approvals it left waiting, nor
    which run each first waited in (what a claim on it is made under).

    A gate in the continuing run is then neither resolved, claimed nor asked again: its call fails with this
    error and nothing runs. Deciding it blind could run a call another run is also running, or ask again for
    a gate under an identity later runs would not share.
    """


# Terminal resume outcomes take precedence over a pause from a sibling call.
_STOP_REASONS = frozenset(
    {
        "cancelled",
        "approval_already_claimed",
        "interaction_already_claimed",
        "resume_input_changed",
        "workflow_resume_unavailable",
    }
)


def _stop_reason(status: Any) -> str | None:
    """Terminal resume decisions, for both live events and reloaded trace records."""
    if isinstance(status, dict):
        code, reason = status.get("code"), status.get("reason")
    else:
        code, reason = getattr(status, "code", None), getattr(status, "reason", None)
    return reason if code == "cancelled" and reason in _STOP_REASONS else None


class RunCancelled(TimbalError):
    """Control-flow signal: the run stops while resolving a pause, and nothing is fed back to the model.

    Raised when a ``Cancel`` value is supplied on the ``resume=`` channel for a
    pending approval gate or ``suspend()`` call: the run ends ``cancelled`` /
    reason ``cancelled``. Unlike a denial, the whole run stops.

    Also when a gate the run this one continues left waiting was already claimed
    by another run continuing it (``reason="approval_already_claimed"``): that
    other run is the one going on with the turn, and this one must not make the
    calls that would follow a second time.
    """

    def __init__(self, message: str = "", *, reason: str = "cancelled") -> None:
        super().__init__(message or "Run cancelled.")
        self.message = message or "Run cancelled."
        self.reason = reason


class GuardrailBlocked(TimbalError):
    """Control-flow signal: a guardrail blocked the run.

    Raised from the agent loop when an input or model_output rail returns a ``block``
    verdict (or a ``retry`` verdict exhausts its budget). ``Runnable._stream`` turns it
    into a normal ``OutputEvent`` with ``status.code="blocked"``,
    ``status.reason="guardrail:{rail}:{stage}"``, and ``output`` set to the user-safe
    blocked message — no exception reaches the caller on the happy path.
    """

    def __init__(
        self,
        rail: str,
        stage: str,
        *,
        reason: str | None = None,
        output: Any = None,
    ) -> None:
        super().__init__(reason or f"Blocked by guardrail '{rail}' at {stage}.")
        self.rail = rail
        self.stage = stage
        self.reason = reason
        self.output = output
        """User-safe output (typically an assistant Message carrying the blocked_message)."""


class ApprovalPolicyError(TimbalError):
    """Error raised when an approval policy callable (requires_approval or
    approval_prompt) raises an exception. Surfaces as a span with status
    ``error`` and reason ``approval_policy_error`` so operators can distinguish
    policy bugs from runnable handler errors."""

    def __init__(self, runnable_path: str, original: BaseException) -> None:
        super().__init__(f"Approval policy raised in {runnable_path}: {original!r}")
        self.runnable_path = runnable_path
        self.original = original


class ImageProcessingError(TimbalError):
    """Error raised when an image file cannot be processed."""


class PDFProcessingError(TimbalError):
    """Error raised when a PDF file cannot be processed."""


class PlatformError(TimbalError):
    """Error raised when a platform API call fails.

    Carries the HTTP ``status_code`` (when the failure came from an HTTP
    response) so callers can branch on it — e.g. treat 404/501 as "endpoint
    not implemented" rather than a hard failure.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ToolProxyUnavailable(TimbalError):
    """Raised when the platform tool proxy can't be used for a tool execution.

    Signals that no proxy is reachable for this run — e.g. no platform config
    (running locally without TIMBAL_API_KEY / TIMBAL_ORG_ID). Callers fall back
    to the original credential error so the user gets an actionable message.
    """


class FallbackExhausted(TimbalError):
    """Error raised when all models in a fallback chain fail."""

    def __init__(self, errors: list[tuple[str, BaseException]]) -> None:
        self.errors = errors
        models = ", ".join(model for model, _ in errors)
        super().__init__(f"All {len(errors)} fallback models failed: {models}")


class WorkflowStepError(TimbalError):
    """Raised when a workflow step fails and the workflow should report error status.

    Carries the original step error dict (when available) so orchestrators can
    surface it on the workflow span without losing the child traceback.
    """

    def __init__(self, step_name: str, step_error: dict[str, Any] | None = None) -> None:
        self.step_name = step_name
        self.step_error = step_error
        message = step_error.get("message") if step_error else f"Step '{step_name}' failed"
        super().__init__(message or f"Step '{step_name}' failed")


class SpanNotFound(TimbalError):
    """Error raised when trying to access a span that doesn't exist in the trace.

    This is raised by step_span() when the requested step has no span,
    meaning it was skipped or never ran. Used in pull-based workflow skip
    logic to determine if a step can execute based on the availability of
    its dependencies' spans/outputs.

    Args:
        step_name: The name of the step whose span was not found.
        message: Optional message describing the error.
    """

    def __init__(self, step_name: str, message: str = "") -> None:
        super().__init__(message or f"Span not found for step '{step_name}'")
        self.step_name = step_name


def bail(message: str | None = None, propagate: bool = True) -> None:
    """Raise an EarlyExit error with the given message.

    Args:
        message: Optional message describing the early exit reason.
        propagate: If True, the early exit propagates to parent orchestrators.
                   If False, it only exits the current runnable. Defaults to True.
    """
    raise EarlyExit(message or "", propagate=propagate)
