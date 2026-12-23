"""Which server a tool may send its login to.

Some tools take the provider's address, or a whole URL, from their arguments. A model writes those, often from
something it read, so an argument never decides where a login goes: the address the connection or the tool's
settings hold comes first, and one from the arguments has to be the provider's own. Each function returns what to
call and raises ``ValueError`` before anything is sent.

Check and call the same parsed URL: two parsers can read a different host in one text. The host is read as it is sent,
``raw_host`` or ``netloc``: ``httpx.URL.host`` is a decoded copy, and decoding fails on some names.
"""

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import httpx

__all__ = [
    "login_address",
    "origin",
    "provider_url",
    "url_on",
]

_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_HOST = re.compile(r"[a-z0-9.-]+")


def _parse(address: str) -> "httpx.URL":
    import httpx

    address = address.strip()
    return httpx.URL(address if _SCHEME.match(address) else f"https://{address}")


def origin(url: "httpx.URL") -> str:
    """The server of `url`, as ``https://<host>[:<port>]``."""
    return f"{url.scheme}://{url.netloc.decode('ascii')}"


def _shown(address: str) -> str:
    """What a message shows of an address: the rest of it can carry a login, a signature or a token."""
    import httpx

    try:
        url = _parse(address)
    except httpx.InvalidURL:
        return "an invalid address"
    return origin(url) if url.raw_host else "an invalid address"


def _refused(provider: str, allowed: str, asked: str) -> ValueError:
    return ValueError(f"{provider} tools send their login only to {allowed}, not to {asked}. Nothing was sent.")


def provider_url(address: str, *hosts: str, provider: str) -> "httpx.URL":
    """`address` if it is one of the provider's own servers over HTTPS.

    `hosts` are server names, or any name under one with a leading dot (``.example.com``). List only domains where
    nobody but the provider answers. An address without a scheme is read as HTTPS.
    """
    import httpx

    try:
        url = _parse(address)
        host = url.raw_host.decode("ascii")
    except (httpx.InvalidURL, UnicodeDecodeError):
        host = ""
    if (
        _HOST.fullmatch(host)
        and any(host.endswith(name) if name.startswith(".") else host == name for name in hosts)
        and url.scheme == "https"
        and url.port is None
        and not url.userinfo
    ):
        return url
    allowed = " or ".join(f"https://{'*' if name.startswith('.') else ''}{name}" for name in hosts)
    raise _refused(provider, allowed, _shown(address))


def url_on(root: str, path: str, *, provider: str) -> "httpx.URL":
    """`path` on the provider's server `root`. A whole URL is fine as long as it names that server."""
    url = path if _SCHEME.match(path) else f"{root}/{path.lstrip('/')}"
    return provider_url(url, _parse(root).raw_host.decode("ascii"), provider=provider)


def login_address(given: str | None, own: str | None, *hosts: str, provider: str) -> str | None:
    """The base address to call, without a trailing slash, or None when there is none.

    `own` is what the connection or the tool's settings hold. It is used as written, and `given`, the argument, can
    only repeat it. Without one, `given` has to be under `hosts`, if the provider has servers of its own.
    """
    import httpx

    if own:
        address = str(_parse(own)).rstrip("/")
        try:
            same = not given or str(_parse(given)).rstrip("/") == address
        except httpx.InvalidURL:
            same = False
        if not same:
            configured, asked = _shown(own), _shown(given)
            if asked == configured:
                asked = "another path there"
            raise _refused(provider, f"the address they are configured with, {configured}", asked)
        return address
    if not given:
        return None
    if hosts:
        return origin(provider_url(given, *hosts, provider=provider))
    return str(_parse(given)).rstrip("/")
