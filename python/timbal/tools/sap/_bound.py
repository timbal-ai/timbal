"""Named SAP operations configured and authorized on the platform."""

from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints

from ...errors import PlatformError
from ...platform.tool_proxy import execute_tool_proxy
from ._access import SAPAccess, SAPTool, Scalar

_IntegrationID = Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]*$")]
_Operation = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")]
_EventID = Annotated[str, StringConstraints(strict=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]
_EntityKey = Annotated[str, StringConstraints(strict=True, pattern=r"^[A-Za-z0-9_-]{1,80}$")]
_Status = Annotated[str, StringConstraints(strict=True, pattern=r"^[A-Za-z0-9_-]{1,64}$")]
_ETag = Annotated[str, StringConstraints(strict=True, pattern=r'^(?:W/)?"[!#-~]{1,128}"$')]
_RECEIPT_STATES = ("pending", "executing", "applied", "rejected", "reconcile", "cancelled")


class SAPBoundRead(SAPTool):
    """Call one named read through the platform without retrieving the connection's credentials."""

    name: str = "sap_bound_read"
    description: str = "Read a page from the configured SAP operation using equality filters."
    read_only: Literal[True] = True
    access: SAPAccess = Field(default_factory=SAPAccess, exclude=True)
    integration: _IntegrationID
    operation: _Operation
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


class SAPBoundStatusUpdate(SAPTool):
    """Submit one status change for human review. Only the platform can apply an approved request."""

    name: str = "sap_bound_status_update"
    description: str = "Request approval of a named SAP status change from a deterministic workflow."
    read_only: Literal[False] = False
    access: SAPAccess = Field(default_factory=SAPAccess, exclude=True)
    integration: _IntegrationID
    operation: _Operation

    async def _invoke(self, event_id: _EventID, entity_key: _EntityKey, status: _Status, etag: _ETag) -> dict:
        async def submit(call):
            # Also validate direct handler calls, which do not pass through Runnable.
            request = self.params_model.model_validate(
                {"event_id": event_id, "entity_key": entity_key, "status": status, "etag": etag}
            )
            params = {"operation": self.operation, **request.model_dump()}
            call.account_input(params)
            try:
                response = await execute_tool_proxy(
                    "sap_odata_status_update", params=params, integration_id=self.integration
                )
            except PlatformError as exc:
                # The platform may quote the submitted fields in its error response.
                raise PlatformError("SAP status request failed.", status_code=exc.status_code) from None
            receipt = response.get("output") if isinstance(response, dict) else None
            if (
                not isinstance(receipt, dict)
                or receipt.get("event_id") != event_id
                or receipt.get("operation") != self.operation
                or receipt.get("state") not in _RECEIPT_STATES
            ):
                raise ValueError("Invalid SAP status request receipt.")
            return {"event_id": event_id, "operation": self.operation, "state": receipt["state"]}

        return await self.access.invoke(self.name, self.operation, submit, route="status_request", document_types=())
