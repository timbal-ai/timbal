"""Standalone voice playground launcher: ``python -m timbal.server.playground``.

Serves ``voice.html`` *without* a running agent underneath. The page detects it
was served raw (no injected runnable meta) and switches to standalone mode,
where you pick a target:

* **Local server** — pick an agent file (``path/to/agent.py::object``) and
  press Start: the page asks *this* launcher to spawn ``python -m
  timbal.server --import_spec … --port …`` from the agent file's directory,
  waits for the healthcheck, and dials it. The child runs in the agent's own
  environment whenever it has one. A uv project with a ``uv.lock`` (beside
  its ``pyproject.toml``, or at the root of its uv workspace) runs under
  ``uv run --frozen``, with ``--extra`` for each of ``server`` and ``voice``
  (and ``voice-livekit`` for LiveKit) that the project declares, as this
  repository does. Without a lock, or without ``uv`` on ``PATH``, the
  nearest ``.venv`` runs it, and only an agent with neither runs on the
  launcher's own interpreter. The launch directory's ``.env`` and then the
  agent's ``.env`` are folded into the child's environment, read as the
  child's ``load_dotenv`` would read them, under what is already set. The
  port is picked automatically unless fixed in the form. Changing the agent
  or port respawns on the next Start. Transport **LiveKit** is local-only: the
  launcher mints a room + caller JWT (stdlib HMAC, no PyJWT) from
  ``LIVEKIT_API_KEY`` / ``LIVEKIT_API_SECRET`` /
  ``TIMBAL_LIVEKIT_URL`` (or ``LIVEKIT_URL``) in the env, the playground
  launch directory's ``.env`` (cwd of ``python -m timbal.server.playground``),
  or the agent's ``.env``. Use ``wss://lk.timbal.ai`` — port 7880 is VPC-only. The child
  gets ``TIMBAL_VOICE_SINGLE_SESSION=1`` so Stop/Start respawns a fresh
  driver. The agent's environment needs ``timbal[voice-livekit]``: a uv
  project that declares a ``voice-livekit`` extra gets it installed by the
  launcher's ``uv run``, any other has to have it installed already.
* **Platform** — a deployed workforce through ``api.timbal.ai`` /
  ``api.dev.timbal.ai``. The page talks to the platform directly (ticket mint
  for WS, bearer-authenticated POST for RTC); the launcher is not involved.

Deliberately free of the server extras (stdlib, and python-dotenv, which
timbal itself depends on): the launcher must work even when no agent project
(and therefore no fastapi/uvicorn environment) is set up yet.
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import hashlib
import hmac
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import tomllib
import uuid
import webbrowser
from collections import deque
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

from dotenv.main import DotEnv
from dotenv.variables import parse_variables

from .. import __version__

_HTML_PATH = Path(__file__).parent / "voice.html"

_LOG_LINES = 400
_STOP_GRACE_SECS = 5.0
_JWT_IN_LOG = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
_URL_IN_LOG = re.compile(r"wss?://\S+")


def redact_child_log(line: str) -> str:
    """Child stdout for the terminal. Event names stay; URLs and tokens do not."""
    return _URL_IN_LOG.sub("[redacted-url]", _JWT_IN_LOG.sub("[redacted]", line))


def playground_page_url(host: str, port: int, transport: str = "") -> str:
    """Page URL. ``transport`` is the query the browser reads before its saved choice."""
    shown = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host
    base = f"http://{shown}:{port}/"
    if transport:
        return f"{base}?transport={transport}"
    return base


def _read_dotenv(path: Path, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """``path``'s variables as the child's ``load_dotenv(path)`` reads them into ``environ``.

    A value the launcher passes on is one the child's own ``load_dotenv`` can
    no longer replace, so python-dotenv parses the file here too (comments,
    quotes and their escapes, ``export``), and ``${VAR}`` takes ``environ``
    (``os.environ`` by default) first, then the file's own lines above it,
    as ``load_dotenv`` does without ``override``. A key with no value is left
    out. A key ``environ`` already has is not: ``load_dotenv`` keeps that one.
    """
    if not path.is_file():
        return {}
    environ = os.environ if environ is None else environ
    values: dict[str, str | None] = {}
    # Line by line, as ``load_dotenv`` reads it: a key set twice is read
    # against what the lines above it set, and the later line wins.
    for key, value in DotEnv(dotenv_path=path, encoding="utf-8", interpolate=False).parse():
        if value is not None:
            scope = {**values, **environ}
            value = "".join(atom.resolve(scope) for atom in parse_variables(value))
        values[key] = value
    return {key: value for key, value in values.items() if value is not None}


def _dotenv_disabled(environ: Mapping[str, str]) -> bool:
    """``PYTHON_DOTENV_DISABLED`` is set as python-dotenv reads it: then ``load_dotenv`` loads nothing."""
    return environ.get("PYTHON_DOTENV_DISABLED", "").casefold() in {"1", "true", "t", "yes", "y"}


def _fold_dotenv(env: dict[str, str], path: Path) -> None:
    """Add ``path``'s variables to ``env`` as ``load_dotenv(path)`` would: what is set stays."""
    if _dotenv_disabled(env):
        return
    for key, value in _read_dotenv(path, env).items():
        env.setdefault(key, value)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def mint_livekit_jwt(
    *,
    api_key: str,
    api_secret: str,
    identity: str,
    room: str,
    ttl_secs: int = 3600,
    name: str | None = None,
    video: dict | None = None,
) -> str:
    """HS256 LiveKit access token. Grant keys are camelCase, matching livekit-server.

    ``video`` replaces the room-join grant. A room-list check passes
    ``{"roomList": True}``. The default grant joins ``room``.
    """
    now = int(time.time())
    grant = (
        video
        if video is not None
        else {
            "roomJoin": True,
            "room": room,
            "canPublish": True,
            "canSubscribe": True,
            "canPublishData": True,
        }
    )
    header = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64url(
        json.dumps(
            {
                "iss": api_key,
                "sub": identity,
                "name": name or identity,
                "nbf": now,
                "iat": now,
                "exp": now + ttl_secs,
                "jti": uuid.uuid4().hex,
                "video": grant,
            },
            separators=(",", ":"),
        ).encode()
    )
    sig = hmac.new(api_secret.encode(), f"{header}.{payload}".encode(), hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url(sig)}"


def livekit_creds(project_dir: Path, launch_dir: Path | None = None) -> tuple[str, str, str]:
    """``(url, api_key, api_secret)``.

    Process env wins, then the playground launch directory's ``.env`` (cwd of
    ``python -m timbal.server.playground``), then the agent file's ``.env``.
    Launch-cwd is what you actually edit when iterating; the agent dir is the
    fallback for a project that ships its own keys.
    """
    launch_dir = Path.cwd() if launch_dir is None else launch_dir
    # Read as the child gets them: the launch .env first, then the agent's.
    environ = dict(os.environ)
    launch_env = _read_dotenv(launch_dir / ".env", environ)
    for key, value in launch_env.items():
        environ.setdefault(key, value)
    file_env = {**_read_dotenv(project_dir / ".env", environ), **launch_env}

    def pick(*names: str) -> str:
        for n in names:
            v = os.environ.get(n)
            if v:
                return v
        for n in names:
            v = file_env.get(n)
            if v:
                return v
        return ""

    return (
        pick("TIMBAL_LIVEKIT_URL", "LIVEKIT_URL"),
        pick("LIVEKIT_API_KEY", "TIMBAL_LIVEKIT_API_KEY"),
        pick("LIVEKIT_API_SECRET", "TIMBAL_LIVEKIT_API_SECRET"),
    )


_LIVEKIT_CHILD_ENV_KEYS = (
    "TIMBAL_VOICE_TRANSPORT",
    "TIMBAL_LIVEKIT_URL",
    "TIMBAL_LIVEKIT_TOKEN",
    "TIMBAL_LIVEKIT_ROOM",
    "TIMBAL_LIVEKIT_CALLER_IDENTITY",
    "TIMBAL_VOICE_SINGLE_SESSION",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _healthy(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}/healthcheck", timeout=0.5) as resp:
            return resp.status in (200, 204)
    except Exception:
        return False


_CHILD_EXTRAS = ("server", "voice")
_LIVEKIT_EXTRA = "voice-livekit"
# Where a virtual environment keeps its interpreter.
_VENV_PYTHON = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")


def _normalize_extra(name: str) -> str:
    """Extras compare lowercased, with a run of ``-``, ``_`` or ``.`` as one ``-`` (PEP 685)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _read_pyproject(path: Path) -> dict | None:
    """``path`` parsed, or ``None`` when it cannot be read.

    Not valid TOML and not UTF-8 are both ``ValueError``s, which ``spawn`` would
    answer as a bad request: a file uv rejects is not the launcher's to refuse.
    """
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except (OSError, ValueError):
        return None


def _table(data: object, *keys: str) -> dict | None:
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data if isinstance(data, dict) else None


def _glob_matches(pattern: list[str], parts: tuple[str, ...]) -> bool:
    """``parts`` (a relative path) matches ``pattern`` segment by segment, ``**`` standing for any number."""
    if not pattern:
        return not parts
    head, *rest = pattern
    if head == "**":
        return any(_glob_matches(rest, parts[index:]) for index in range(len(parts) + 1))
    return bool(parts) and fnmatch.fnmatchcase(parts[0], head) and _glob_matches(rest, parts[1:])


def _listed(patterns: object, parts: tuple[str, ...]) -> bool:
    if not isinstance(patterns, list):
        return False
    return any(
        _glob_matches([segment for segment in re.split(r"[/\\]", pattern) if segment not in ("", ".")], parts)
        for pattern in patterns
        if isinstance(pattern, str)
    )


def _workspace_root(project: Path) -> Path | None:
    """The root of the uv workspace ``project`` is a member of, or ``None``.

    As uv decides it: the first ``pyproject.toml`` above the project is the
    root when its ``[tool.uv.workspace]`` lists the project in ``members`` and
    not in ``exclude``. Any other file there leaves the project on its own.
    """
    for directory in project.parents:
        pyproject = directory / "pyproject.toml"
        if not pyproject.is_file():
            continue
        workspace = _table(_read_pyproject(pyproject), "tool", "uv", "workspace")
        if workspace is None:
            return None
        parts = project.relative_to(directory).parts
        listed = _listed(workspace.get("members"), parts) and not _listed(workspace.get("exclude"), parts)
        return directory if listed else None
    return None


def _locked_project(agent_dir: Path) -> dict | None:
    """The agent's uv project, parsed, when ``uv run --frozen`` can run it.

    The project is the nearest ``pyproject.toml`` at or above ``agent_dir``,
    as uv finds it. Its lock is the ``uv.lock`` beside it, or the one at the
    root of the uv workspace it is a member of. ``None`` without that lock,
    where ``--frozen`` fails, or when the file cannot be read.
    """
    for directory in (agent_dir, *agent_dir.parents):
        pyproject = directory / "pyproject.toml"
        if not pyproject.is_file():
            continue
        data = _read_pyproject(pyproject)
        if data is None:
            return None
        root = directory
        if _table(data, "tool", "uv", "workspace") is None:
            root = _workspace_root(directory) or directory
        return data if (root / "uv.lock").is_file() else None
    return None


def _venv_python(agent_dir: Path) -> Path | None:
    """The interpreter of the nearest ``.venv`` at or above ``agent_dir``, where ``uv run`` finds one too.

    Not resolved: a virtual environment's interpreter is often a link to the
    base one, which run by its own path does not see the environment.
    """
    for directory in (agent_dir, *agent_dir.parents):
        python = directory.joinpath(".venv", *_VENV_PYTHON)
        if python.is_file():
            return python
    return None


def _child_command(agent_dir: Path, extras: tuple[str, ...]) -> list[str]:
    """How the child's ``python`` starts: in the agent's own environment whenever it has one.

    A locked uv project runs under ``uv run --frozen``, with ``--extra`` for
    each of ``extras`` the project declares: naming one it does not declare
    fails, and a project that depends on ``timbal[all]`` declares none.
    Otherwise, or with no ``uv`` on ``PATH``, the nearest ``.venv`` runs it,
    and only an agent with neither runs on the launcher's own interpreter. A
    locked project with no ``uv`` and no ``.venv`` is a ``ValueError``.
    """
    project = _locked_project(agent_dir)
    if project is not None and shutil.which("uv") is not None:
        table = _table(project, "project", "optional-dependencies") or {}
        declared = {_normalize_extra(str(name)) for name in table}
        cmd = ["uv", "run", "--frozen"]
        for extra in extras:
            if _normalize_extra(extra) in declared:
                cmd.extend(["--extra", extra])
        return [*cmd, "python"]
    python = _venv_python(agent_dir)
    if python is not None:
        return [str(python)]
    if project is not None:
        raise ValueError("'uv' was not found on PATH — install uv or start the server manually.")
    return [sys.executable or "python3"]


class ChildServer:
    """The single ``timbal.server`` subprocess this launcher manages."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._port: int | None = None
        self._import_spec: str | None = None
        self._requested_spec: str | None = None
        """The spec exactly as the client sent it — echoed in status so the page
        can tell whether the running child matches its form without having to
        replicate the launcher's path resolution."""
        self._logs: deque[str] = deque(maxlen=_LOG_LINES)
        self._transport: str | None = None
        self._livekit: dict[str, str] | None = None

    def _reader(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            text = line.rstrip("\n")
            self._logs.append(text)
            # The pipe is the only copy of the child log. The terminal otherwise
            # stays empty, which is not a missing STT session.
            print(redact_child_log(text), file=sys.stderr, flush=True)  # noqa: T201

    def spawn(self, import_spec: str, port: int | None = None, transport: str = "ws") -> dict:
        spec = import_spec.strip()
        parts = spec.split("::")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError("Import spec must look like 'path/to/agent.py::object_name'.")
        spec_path = Path(parts[0]).expanduser()
        if not spec_path.is_absolute():
            spec_path = Path.cwd() / spec_path
        spec_path = spec_path.resolve()
        if not spec_path.is_file():
            raise ValueError(f"No such file: {spec_path}")
        resolved_spec = f"{spec_path}::{parts[1]}"
        kind = (transport or "ws").strip().lower()
        extras = (*_CHILD_EXTRAS, _LIVEKIT_EXTRA) if kind == "livekit" else _CHILD_EXTRAS
        python = _child_command(spec_path.parent, extras)
        livekit_plan: tuple[str, str, str] | None = None
        if kind == "livekit":
            livekit_plan = livekit_creds(spec_path.parent)
            if not all(livekit_plan):
                raise ValueError(
                    "LiveKit needs TIMBAL_LIVEKIT_URL (or LIVEKIT_URL) plus "
                    "LIVEKIT_API_KEY and LIVEKIT_API_SECRET in the environment, "
                    "the .env next to where you launched the playground, or "
                    "the agent's .env. Browser clients must use wss://… "
                    "(port 7880 is VPC-only)."
                )

        with self._lock:
            self._stop_locked()
            child_port = port or _free_port()
            # Under uv, ``--frozen`` keeps a dirty uv.lock untouched. The extras
            # are outside the default sync set, so a fresh ``uv run`` does not
            # install livekit.rtc unless named. ``UV_NO_SYNC`` still wins when
            # the caller has already synced and must not let this child
            # rewrite the environment.
            cmd = [*python]
            cmd.extend(
                [
                    "-u",
                    "-m",
                    "timbal.server",
                    "--import_spec",
                    resolved_spec,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(child_port),
                ]
            )
            self._logs.clear()
            self._logs.append(f"$ {' '.join(cmd)}  (cwd: {spec_path.parent})")
            # cwd = the agent file's directory: `uv run` walks up from there to
            # find the agent project's pyproject/venv. Neither uv nor the
            # child's load_dotenv (it looks above the timbal package the child
            # imports) reads the agent's .env, so it is folded in below. The
            # playground itself is often launched from a different tree (the
            # monorepo root) whose .env holds LIVEKIT_* / provider keys: that
            # one is folded in first and wins, so Play sees them without
            # exporting anything. Process env still wins over both.
            # TIMBAL_VOICE_WARMUP=1: playground children pre-load the voice
            # stack so picking "Smart Turn" on first Start doesn't eat the
            # ONNX/HuggingFace cold path; production servers gate warmup on
            # actual voice intent (see server.voice.voice_warmup_intended).
            # ``-u`` / PYTHONUNBUFFERED: a pipe would otherwise block-buffer
            # the child's logs until the process exits, so the playground
            # terminal would stay empty during the call.
            env = {**os.environ, "TIMBAL_VOICE_WARMUP": "1", "PYTHONUNBUFFERED": "1"}
            _fold_dotenv(env, Path.cwd() / ".env")
            _fold_dotenv(env, spec_path.parent / ".env")
            for k in _LIVEKIT_CHILD_ENV_KEYS:
                env.pop(k, None)
            livekit: dict[str, str] | None = None
            if livekit_plan is not None:
                url, api_key, api_secret = livekit_plan
                room = f"pg-{uuid.uuid4().hex[:12]}"
                agent_id = "agent"
                caller_id = "playground"
                env.update(
                    {
                        "TIMBAL_VOICE_TRANSPORT": "livekit",
                        "TIMBAL_LIVEKIT_URL": url,
                        "TIMBAL_LIVEKIT_TOKEN": mint_livekit_jwt(
                            api_key=api_key,
                            api_secret=api_secret,
                            identity=agent_id,
                            room=room,
                        ),
                        "TIMBAL_LIVEKIT_ROOM": room,
                        "TIMBAL_LIVEKIT_CALLER_IDENTITY": caller_id,
                        "TIMBAL_VOICE_SINGLE_SESSION": "1",
                    }
                )
                livekit = {
                    "url": url,
                    "token": mint_livekit_jwt(
                        api_key=api_key,
                        api_secret=api_secret,
                        identity=caller_id,
                        room=room,
                    ),
                    "identity": caller_id,
                    "room": room,
                }
                self._logs.append(f"livekit room {room} @ {url}")
            proc = subprocess.Popen(  # noqa: S603
                cmd,
                cwd=spec_path.parent,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            self._proc = proc
            self._port = child_port
            self._import_spec = resolved_spec
            self._requested_spec = spec
            self._transport = kind
            self._livekit = livekit
            threading.Thread(target=self._reader, args=(proc,), daemon=True).start()
            return self.status_locked()

    def stop(self) -> dict:
        with self._lock:
            self._stop_locked()
            return self.status_locked()

    def _stop_locked(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=_STOP_GRACE_SECS)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=_STOP_GRACE_SECS)
        self._proc = None
        self._port = None
        self._import_spec = None
        self._requested_spec = None
        self._transport = None
        self._livekit = None

    def status(self) -> dict:
        with self._lock:
            return self.status_locked()

    def status_locked(self) -> dict:
        proc = self._proc
        if proc is None:
            # Keep the last logs around so a crash is inspectable after stop.
            return {"state": "stopped", "logs": list(self._logs)}
        extra: dict = {}
        if self._transport:
            extra["transport"] = self._transport
        if self._livekit:
            extra["livekit"] = self._livekit
        exit_code = proc.poll()
        if exit_code is not None:
            return {
                "state": "exited",
                "exit_code": exit_code,
                "port": self._port,
                "import_spec": self._import_spec,
                "requested_import_spec": self._requested_spec,
                "logs": list(self._logs),
                **extra,
            }
        state = "running" if _healthy(self._port) else "starting"
        return {
            "state": state,
            "pid": proc.pid,
            "port": self._port,
            "import_spec": self._import_spec,
            "requested_import_spec": self._requested_spec,
            "logs": list(self._logs),
            **extra,
        }


def _make_handler(child: ChildServer, default_import_spec: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = f"timbal-playground/{__version__}"

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass  # keep the terminal usable; the page shows child logs itself

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/", "/voice"):
                body = _HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/launcher/status":
                self._send_json(
                    200,
                    {
                        "launcher": {"version": __version__, "default_import_spec": default_import_spec},
                        "child": child.status(),
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send_json(400, {"error": "invalid JSON body"})
                return
            if path == "/launcher/spawn":
                import_spec = str(body.get("import_spec") or "").strip()
                if not import_spec:
                    self._send_json(400, {"error": "import_spec is required"})
                    return
                port = body.get("port")
                transport = str(body.get("transport") or "ws").strip().lower()
                try:
                    status = child.spawn(
                        import_spec,
                        port=int(port) if port else None,
                        transport=transport,
                    )
                except ValueError as e:
                    self._send_json(400, {"error": str(e)})
                    return
                except OSError as e:
                    self._send_json(500, {"error": f"spawn failed: {e}"})
                    return
                self._send_json(200, {"child": status})
                return
            if path == "/launcher/stop":
                self._send_json(200, {"child": child.stop()})
                return
            self._send_json(404, {"error": "not found"})

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Standalone Timbal voice playground.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind the playground to.")
    parser.add_argument("--port", type=int, default=7777, help="Port to bind the playground to.")
    parser.add_argument(
        "--import_spec",
        "--import-spec",
        dest="import_spec",
        type=str,
        default="",
        help="Default import spec prefilled in the page's spawn field (path/to/agent.py::object).",
    )
    parser.add_argument("--no-open", action="store_true", help="Don't open the browser automatically.")
    parser.add_argument(
        "--default-transport",
        default="",
        choices=("", "ws", "webrtc", "livekit"),
        help="Open the page with ?transport= so the browser selects it ahead of a saved choice.",
    )
    args = parser.parse_args(argv)

    child = ChildServer()
    handler = _make_handler(child, args.import_spec)
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    url = playground_page_url(args.host, args.port, args.default_transport)
    print(f"Voice playground at {url}")  # noqa: T201
    if not args.no_open:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        child.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
