"""Read-only SAP operations configured and authorized on the platform."""

from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints

from ...platform.tool_proxy import execute_tool_proxy
from ._access import SAPAccess, SAPTool, Scalar


class SAPBoundRead(SAPTool):
    """Call one named read through the platform without retrieving the connection's credentials."""

    name: str = "sap_bound_read"
    description: str = "Read a page from the configured SAP operation using equality filters."
    read_only: Literal[True] = True
    access: SAPAccess = Field(default_factory=SAPAccess, exclude=True)
    integration: Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]*$")]
    operation: Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")]
    backend: Literal["odata", "hana"]

    def model_post_init(self, __context: Any) -> None:
        # Keep OData continuation tokens out of the HANA tool's public schema.
        if self.backend == "hana":
            self.handler = self._invoke_hana
        super().model_post_init(__context)

    async def _invoke_hana(
        self, filters: dict[str, Scalar] | None = None, limit: int | None = None, offset: int = 0
    ) -> dict:
        return await self._invoke(filters, limit, offset)

    async def _invoke(
        self,
        filters: dict[str, Scalar] | None = None,
        limit: int | None = None,
        offset: int = 0,
        skiptoken: str | None = None,
    ) -> dict:
        async def run(call):
            if (limit is not None and limit <= 0) or offset < 0 or (skiptoken is not None and offset):
                raise ValueError("Invalid SAP page size, offset or continuation.")
            params: dict[str, Any] = {"operation": self.operation, "offset": offset}
            if filters is not None:
                params["filters"] = filters
            if limit is not None:
                params["limit"] = limit
            if skiptoken is not None:
                params["skiptoken"] = skiptoken
            call.account_input(params)
            response = await execute_tool_proxy(
                f"sap_{self.backend}_read", params=params, integration_id=self.integration
            )
            return response["output"]

        return await self.access.invoke(
            self.name, self.operation, run, route="hana_view" if self.backend == "hana" else "published_api"
        )
