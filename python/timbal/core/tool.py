import inspect
from collections.abc import Callable
from functools import cached_property
from typing import Any, Literal

# `override` was introduced in Python 3.12; use `typing_extensions` for compatibility with older versions
try:
    from typing import override
except ImportError:
    from typing_extensions import override

from pydantic import BaseModel, Field, SkipValidation, computed_field, model_validator

from ..errors import CredentialNotAvailable, PlatformError, ToolProxyUnavailable
from ..platform.tool_proxy import execute_tool_proxy
from ..state import _record_tool_requests
from ..utils import create_model_from_handler
from .runnable import Runnable
from .tool_result_offload import ToolResultLimit


class Tool(Runnable):
    """A Tool is a Runnable that wraps a callable function or method.

    Tools automatically introspect the handler function to:
    - Generate parameter models from function signatures
    - Determine execution characteristics (sync/async, generator, etc.)
    - Extract return type annotations
    - Auto-generate names from function names

    Tools are the basic building blocks that can be used standalone or
    composed into more complex Agents and Workflows.
    """

    handler: SkipValidation[Callable[..., Any]]
    """The callable function or method that this tool wraps."""

    record_default_request_usage: bool = Field(
        default=True,
        description=(
            "If True, a successful run increments ``{name}:requests`` on the trace (framework billing default). "
            "Set False for internal tools (e.g. the Agent's LLM wrapper)."
        ),
    )

    pin_result: bool = Field(
        default=False,
        description=(
            "If True, the agent marks this tool's results as pinned, so memory compaction never "
            "drops or truncates them. Use for tools whose output is durable context the model must "
            "keep referencing (e.g. loaded skill documentation)."
        ),
    )

    read_only: bool = Field(
        default=False,
        description=(
            "Declares that the tool only reads: it sends, writes, deletes and buys nothing. "
            "Turns run with tool_policy='read_only' (e.g. ChatSession.wake) offer only these. "
            "MCP tools take it from the server's readOnlyHint."
        ),
    )

    defer_loading: bool = Field(
        default=False,
        description=(
            "Keep this tool's schema out of the model's context until it searches for it "
            "(Agent.tool_search). Claude 4.5+ and OpenAI gpt-5.4+ (Responses API) search natively; "
            "others get a search_tools tool. "
            "For large catalogs (many MCP tools); keep the few tools used on most turns loaded."
        ),
    )

    interruptible: bool | None = Field(
        default=None,
        description=(
            "Whether a 'now' message (ChatSession.send(mode='now')) may cancel this tool mid-run; it then "
            "returns an interrupted result. None follows read_only: readers are cut, anything that acts "
            "runs to the end before the message is delivered."
        ),
    )

    search_group: str | None = Field(
        default=None,
        description=(
            "Deferred tools sharing a group are offered to OpenAI's tool search as one namespace, so the "
            "model first sees one short entry instead of every tool's description. MCPServer sets its name."
        ),
    )

    result_limit: ToolResultLimit | int | None | Literal["inherit"] = Field(
        default="inherit",
        description=(
            "Size limit applied to this tool's results when they are produced (see "
            "timbal.core.tool_result_offload). 'inherit' (default) uses the agent's "
            "tool_result_limit; an int is shorthand for ToolResultLimit(threshold=int); "
            "None exempts this tool entirely. Pinned tools (pin_result=True) are always exempt."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def validate_handler_and_name(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Validate handler and auto-generate tool name if not provided.

        This validator runs before Pydantic model creation and:
        1. Ensures the handler is a proper function, not a Runnable instance
        2. Automatically extracts the function name to use as the tool name when no explicit name is provided

        Args:
            values: Raw input values for tool creation

        Returns:
            Updated values dict with name field populated

        Raises:
            ValueError: If handler is missing, is a Runnable, has no __name__, or is a lambda without explicit name
        """
        handler = values.get("handler", None)
        if handler is None:
            raise ValueError("You must provide a handler when creating a tool.")

        # Check if handler is a Runnable instance
        if isinstance(handler, Runnable):
            raise ValueError(
                "Handler cannot be a Runnable instance. Tools should wrap any other python callable. "
                "If you want to compose Runnables, use an Agent or Workflow instead, or modify the properties of the Runnable itself."
            )

        if "name" not in values:
            # If the subclass declares a default for name, let Pydantic apply it.
            from pydantic_core import PydanticUndefined

            name_field = cls.model_fields.get("name")
            if name_field is not None and name_field.default is not PydanticUndefined:
                pass
            else:
                handler_name = getattr(handler, "__name__", None)
                if handler_name is None:
                    raise ValueError(
                        "Handler must be a function or lambda with a __name__ attribute. "
                        "If you are using a callable object or functools.partial, please provide a 'name' explicitly."
                    )
                if handler_name == "<lambda>":
                    raise ValueError("A name must be specified when using a lambda function as a tool.")
                values["name"] = handler_name

        return values

    def model_post_init(self, __context: Any) -> None:
        """Initialize tool-specific attributes after Pydantic model creation.

        This method introspects the handler function to determine its execution
        characteristics, which are used by the base Runnable class to determine
        how to execute the handler.
        """
        super().model_post_init(__context)
        self._path = self.name

        inspect_result = self._inspect_callable(
            self.handler,
            allow_required_params=True,
            allow_gen=True,
            allow_async_gen=True,
        )

        self._is_orchestrator = False
        self._is_coroutine = inspect_result["is_coroutine"]
        self._is_gen = inspect_result["is_gen"]
        self._is_async_gen = inspect_result["is_async_gen"]
        self._dependencies = inspect_result["dependencies"]

    @override
    def _record_default_usage(self) -> None:
        if self.record_default_request_usage:
            _record_tool_requests(self.name)

    def _proxy_name(self) -> str:
        """The name the platform knows this tool by.

        ``name`` is the user's to choose (workflow steps are usually renamed), so a tool from ``timbal.tools``,
        or a subclass of one, goes by the name its framework class declares. Any other tool goes by its own.
        """
        for cls in type(self).__mro__:
            if cls.__module__.startswith("timbal.tools.") and issubclass(cls, Tool):
                declared = cls.model_fields["name"].default
                if isinstance(declared, str):
                    return declared
        return self.name

    def _proxy_params(self, validated_input: dict[str, Any]) -> dict[str, Any]:
        """Allow tools to apply non-secret settings to the arguments sent to the platform proxy."""
        return validated_input

    @override
    async def _execute_simple(self, validated_input: dict[str, Any]) -> Any:
        """Execute a non-streaming handler locally; on missing credentials, run via
        platform tool proxy. Same fallback contract as :meth:`_execute_handler`
        (which covers streaming handlers) — see its docstring for the rationale.
        """
        cred_error: CredentialNotAvailable | None = None
        try:
            return await super()._execute_simple(validated_input)
        except CredentialNotAvailable as e:
            # Captured and handled outside the except block so proxy failures
            # don't implicitly chain the credential error (see _execute_handler).
            cred_error = e

        from ..state import get_run_context

        try:
            return await execute_tool_proxy(self._proxy_name(), self._proxy_params(validated_input))
        except ToolProxyUnavailable:
            run_context = get_run_context()
            if run_context is None or run_context.platform_config is None:
                # Local run without platform config — fall back to credential error.
                raise cred_error from None
            raise
        except PlatformError as proxy_error:
            # 403 is what the platform returns when no proxy is available for this
            # tool (no service-account credentials configured). 404/501 are kept as
            # fallbacks. In all these cases, surface the actionable credential error.
            if proxy_error.status_code in (403, 404, 501):
                raise cred_error from None
            raise

    @override
    async def _execute_handler(
        self,
        validated_input: dict[str, Any],
        run_context: Any,
        span: Any,
        event_queue: Any = None,
    ):
        """Execute handler locally; on missing credentials, run via platform tool proxy.

        If no proxy is reachable for this tool — the platform has no proxy for it
        (HTTP 403, or 404/501 fallbacks), or there's no platform config at all
        (e.g. running locally) — re-raise the original ``CredentialNotAvailable``
        so the user gets the actionable "configure credentials locally" message
        instead of an opaque platform error.

        When platform auth is configured but org/subject is missing (e.g.
        ``TIMBAL_API_KEY`` without ``TIMBAL_ORG_ID``), propagate
        ``ToolProxyUnavailable`` so the user fixes platform setup rather than
        local provider credentials.

        Note: non-streaming handlers reached through this method (background
        mode) already get proxy fallback inside ``_execute_simple``; the catch
        here can then only re-fire on the re-raised credential error, causing
        at most one redundant proxy attempt on an already-failing path.
        """
        cred_error: CredentialNotAvailable | None = None
        try:
            async for event, final_output, collector in super()._execute_handler(
                validated_input, run_context, span, event_queue
            ):
                yield (event, final_output, collector)
        except CredentialNotAvailable as e:
            # Capture and fall through instead of calling the proxy here: anything
            # raised inside this except block would implicitly chain the credential
            # error as __context__, making unrelated proxy failures read as auth
            # problems in tracebacks.
            cred_error = e

        if cred_error is None:
            return

        try:
            output = await execute_tool_proxy(self._proxy_name(), self._proxy_params(validated_input))
        except ToolProxyUnavailable:
            if run_context.platform_config is None:
                # Local run without platform config — fall back to credential error.
                raise cred_error from None
            raise
        except PlatformError as proxy_error:
            # 403 is what the platform returns when no proxy is available for this
            # tool (no service-account credentials configured). 404/501 are kept as
            # fallbacks. In all these cases, surface the actionable credential error.
            if proxy_error.status_code in (403, 404, 501):
                raise cred_error from None
            raise
        yield (None, output, None)

    @override
    def nest(self, parent_path: str) -> None:
        """See base class."""
        # A dynamic catalog can return the same tools on every step.
        path = f"{parent_path}.{self.name}"
        if type(self) is not Tool or self._path != path:
            self._path = path

    @override
    @computed_field
    @cached_property
    def params_model(self) -> BaseModel:
        """See base class."""
        if self.name == "llm":
            from .llm.router import _llm_params_model, _llm_router

            if self.handler is _llm_router:
                return _llm_params_model()
        name = self.name.title().replace("_", "") + "Params"
        return create_model_from_handler(name=name, handler=self.handler)

    @override
    @computed_field
    @cached_property
    def return_model(self) -> Any:
        """See base class."""
        handler_argspec = inspect.getfullargspec(self.handler)
        handler_return_annotation = handler_argspec.annotations.get("return", Any)
        return handler_return_annotation
