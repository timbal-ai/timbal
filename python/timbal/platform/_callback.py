"""Sign only deployed service-to-API callbacks, after HTTPX encodes the request."""

import hashlib
import hmac
import os
import re
import secrets
import time
from collections.abc import Generator

import httpx


class _CallbackAuth(httpx.Auth):
    requires_request_body = True

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        project = os.environ["TIMBAL_PROJECT_ID"]
        env = os.environ["TIMBAL_PROJECT_ENV_ID"]
        key = os.environ["TIMBAL_CALLBACK_KEY"]
        token = os.environ["TIMBAL_PROJECT_SECRET"]
        url = request.url
        if (
            url.scheme != "https"
            or url.host != f"e{env}.deployments.timbal.ai"
            or request.headers.get("host") != url.host
            or url.port is not None
            or url.userinfo
            or not url.path.startswith("/api/")
            or re.match(r"^/api/(auth|__timbal)(/|$)", url.path, re.IGNORECASE)
            or request.headers.get("authorization") != f"Bearer {token}"
            or not re.fullmatch(r"[a-f0-9]{64}", key)
            or key == token
            or not all(re.fullmatch(r"[1-9][0-9]*", value) for value in (env, project))
        ):
            raise ValueError("Invalid project API callback target or credentials")

        fields = f"{int(time.time())}.{secrets.token_hex(16)}.{hashlib.sha256(request.content).hexdigest()}"
        message = "\n".join(
            [
                "timbal-callback-v1",
                project,
                env,
                request.method,
                url.raw_path.decode("ascii"),
                request.headers.get("content-type", ""),
                hashlib.sha256(token.encode()).hexdigest(),
                fields,
            ]
        )
        signature = hmac.new(bytes.fromhex(key), message.encode(), hashlib.sha256).hexdigest()
        request.headers["x-timbal-callback"] = f"v1.{fields}.{signature}"
        yield request


def callback_auth(service: str | None, headers: dict[str, str]) -> _CallbackAuth | None:
    """Never upgrade a human, external service, or local development call to a project credential."""
    if service != "api" or not os.getenv("TIMBAL_PROJECT_ENV_ID") or not os.getenv("TIMBAL_CALLBACK_KEY"):
        return None
    token = os.getenv("TIMBAL_PROJECT_SECRET")
    if not token or httpx.Headers(headers).get("authorization") != f"Bearer {token}":
        return None
    return _CallbackAuth()
