"""Playground launcher: stdlib LiveKit JWT mint + creds resolution."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import subprocess
import sys
from pathlib import Path

import pytest
from timbal.server import playground
from timbal.server.playground import ChildServer, livekit_creds, mint_livekit_jwt

ROOT = Path(__file__).resolve().parents[3]
_REPO_EXTRAS = ("server", "voice", "voice-livekit")
_SERVER_ARGS = ["-u", "-m", "timbal.server", "--import_spec"]
_LIVEKIT_CREDS = (("TIMBAL_LIVEKIT_URL", "wss://x"), ("LIVEKIT_API_KEY", "k"), ("LIVEKIT_API_SECRET", "s"))

_LIVEKIT_ENV = (
    "TIMBAL_LIVEKIT_URL",
    "LIVEKIT_URL",
    "LIVEKIT_API_KEY",
    "TIMBAL_LIVEKIT_API_KEY",
    "LIVEKIT_API_SECRET",
    "TIMBAL_LIVEKIT_API_SECRET",
)


def _project(root: Path, extras: tuple[str, ...], *, lock: bool = True) -> None:
    """A ``pyproject.toml`` declaring ``extras`` at ``root``, with a ``uv.lock`` unless ``lock`` is false."""
    lines = ["[project]", 'name = "demo"', 'version = "0.1.0"', "", "[project.optional-dependencies]"]
    lines += [f'"{extra}" = []' for extra in extras]
    (root / "pyproject.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if lock:
        (root / "uv.lock").write_text("version = 1\n", encoding="utf-8")


class _FakeProc:
    """Just enough of a Popen for ``ChildServer.spawn`` to keep a handle."""

    pid = 1
    stdout = iter(())

    def poll(self) -> None:
        return None

    def terminate(self) -> None:
        return None

    def kill(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002
        return 0


def _b64url_decode(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def _verify(token: str, secret: str) -> tuple[dict, dict]:
    header_b64, payload_b64, sig_b64 = token.split(".")
    expected = hmac.new(secret.encode(), f"{header_b64}.{payload_b64}".encode(), hashlib.sha256).digest()
    assert _b64url_decode(sig_b64) == expected
    header = json.loads(_b64url_decode(header_b64))
    payload = json.loads(_b64url_decode(payload_b64))
    return header, payload


class TestMintLivekitJwt:
    def test_hs256_roundtrip_and_grants(self) -> None:
        token = mint_livekit_jwt(
            api_key="APIxxx",
            api_secret="supersecret",
            identity="playground",
            room="pg-abc",
        )
        header, payload = _verify(token, "supersecret")
        assert header == {"alg": "HS256", "typ": "JWT"}
        assert payload["iss"] == "APIxxx"
        assert payload["sub"] == "playground"
        assert payload["video"] == {
            "roomJoin": True,
            "room": "pg-abc",
            "canPublish": True,
            "canSubscribe": True,
            "canPublishData": True,
        }
        assert payload["exp"] > payload["nbf"]
        assert payload["iat"] == payload["nbf"]


class TestLivekitCreds:
    def test_dotenv_then_env_override(self, tmp_path, monkeypatch) -> None:
        (tmp_path / ".env").write_text(
            'LIVEKIT_URL="wss://file.example"\nLIVEKIT_API_KEY=filekey\nLIVEKIT_API_SECRET=filesecret\n',
            encoding="utf-8",
        )
        monkeypatch.delenv("TIMBAL_LIVEKIT_URL", raising=False)
        monkeypatch.delenv("LIVEKIT_URL", raising=False)
        monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
        monkeypatch.delenv("TIMBAL_LIVEKIT_API_KEY", raising=False)
        monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
        monkeypatch.delenv("TIMBAL_LIVEKIT_API_SECRET", raising=False)
        url, key, secret = livekit_creds(tmp_path, launch_dir=tmp_path)
        assert (url, key, secret) == ("wss://file.example", "filekey", "filesecret")

        monkeypatch.setenv("LIVEKIT_API_KEY", "envkey")
        monkeypatch.setenv("TIMBAL_LIVEKIT_URL", "wss://lk.timbal.ai")
        url, key, secret = livekit_creds(tmp_path, launch_dir=tmp_path)
        assert url == "wss://lk.timbal.ai"
        assert key == "envkey"
        assert secret == "filesecret"

    def test_timbal_aliases(self, tmp_path, monkeypatch) -> None:
        for n in (
            "TIMBAL_LIVEKIT_URL",
            "LIVEKIT_URL",
            "LIVEKIT_API_KEY",
            "TIMBAL_LIVEKIT_API_KEY",
            "LIVEKIT_API_SECRET",
            "TIMBAL_LIVEKIT_API_SECRET",
        ):
            monkeypatch.delenv(n, raising=False)
        (tmp_path / ".env").write_text(
            "TIMBAL_LIVEKIT_URL=wss://from-file\nTIMBAL_LIVEKIT_API_KEY=k\nTIMBAL_LIVEKIT_API_SECRET=s\n",
            encoding="utf-8",
        )
        assert livekit_creds(tmp_path, launch_dir=tmp_path) == ("wss://from-file", "k", "s")

    def test_launch_cwd_env_wins_over_agent_dir(self, tmp_path, monkeypatch) -> None:
        """Play is launched from a different tree than the agent file — the
        cwd ``.env`` is the one you actually edit."""
        for n in (
            "TIMBAL_LIVEKIT_URL",
            "LIVEKIT_URL",
            "LIVEKIT_API_KEY",
            "TIMBAL_LIVEKIT_API_KEY",
            "LIVEKIT_API_SECRET",
            "TIMBAL_LIVEKIT_API_SECRET",
        ):
            monkeypatch.delenv(n, raising=False)
        agent_dir = tmp_path / "agent"
        launch_dir = tmp_path / "launch"
        agent_dir.mkdir()
        launch_dir.mkdir()
        (agent_dir / ".env").write_text(
            "LIVEKIT_URL=wss://agent.example\nLIVEKIT_API_KEY=agentk\nLIVEKIT_API_SECRET=agents\n",
            encoding="utf-8",
        )
        (launch_dir / ".env").write_text(
            "LIVEKIT_URL=wss://launch.example\nLIVEKIT_API_KEY=launchk\nLIVEKIT_API_SECRET=launchs\n",
            encoding="utf-8",
        )
        assert livekit_creds(agent_dir, launch_dir=launch_dir) == (
            "wss://launch.example",
            "launchk",
            "launchs",
        )

    def test_launch_cwd_env_fills_in_when_agent_has_none(self, tmp_path, monkeypatch) -> None:
        for n in (
            "TIMBAL_LIVEKIT_URL",
            "LIVEKIT_URL",
            "LIVEKIT_API_KEY",
            "TIMBAL_LIVEKIT_API_KEY",
            "LIVEKIT_API_SECRET",
            "TIMBAL_LIVEKIT_API_SECRET",
        ):
            monkeypatch.delenv(n, raising=False)
        agent_dir = tmp_path / "agent"
        launch_dir = tmp_path / "launch"
        agent_dir.mkdir()
        launch_dir.mkdir()
        (launch_dir / ".env").write_text(
            "TIMBAL_LIVEKIT_URL=wss://lk.timbal.ai\nLIVEKIT_API_KEY=k\nLIVEKIT_API_SECRET=s\n",
            encoding="utf-8",
        )
        assert livekit_creds(agent_dir, launch_dir=launch_dir) == (
            "wss://lk.timbal.ai",
            "k",
            "s",
        )


_LAUNCH_DOTENV = """\
export PG_SHARED=from-launch
PG_LAUNCH_HOST=https://launch.example  # trailing comment
"""
_AGENT_DOTENV = """\
# a comment line
export PG_KEY=sk-abc  # prod key
PG_URL=${PG_HOST}/v1
PG_FROM_LAUNCH=${PG_LAUNCH_HOST}/x
PG_OWN=${PG_KEY}-own
PG_DEFAULT=${PG_MISSING:-fallback}
PG_ML="a\\nb"
PG_SQ='raw\\n'
PG_EMPTY=
PG_BARE
PG_SHARED=from-agent
PG_SEES_SHARED=${PG_SHARED}
PG_SET=from-agent
PG_SEES_SET=${PG_SET}
PG_PATH=/a
PG_PATH=${PG_PATH}:/b
PG_A=1
PG_B=${PG_A}
PG_A=2
"""
_DOTENV_KEYS = (
    "PG_SHARED",
    "PG_LAUNCH_HOST",
    "PG_KEY",
    "PG_URL",
    "PG_FROM_LAUNCH",
    "PG_OWN",
    "PG_DEFAULT",
    "PG_ML",
    "PG_SQ",
    "PG_EMPTY",
    "PG_BARE",
    "PG_SEES_SHARED",
    "PG_SET",
    "PG_SEES_SET",
    "PG_PATH",
    "PG_A",
    "PG_B",
)


def _dotenv_files(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    """A launch folder and an agent folder with ``.env`` files python-dotenv reads differently from a naive split.

    The process sets ``PG_HOST`` and ``PG_SET``. Returns ``(launch, agent folder)``; cwd is the launch folder.
    """
    for key in (*_DOTENV_KEYS, "PG_MISSING", "PYTHON_DOTENV_DISABLED"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PG_HOST", "https://api.example")
    monkeypatch.setenv("PG_SET", "from-process")
    launch = tmp_path / "launch"
    agent_dir = tmp_path / "agent"
    launch.mkdir()
    agent_dir.mkdir()
    (launch / ".env").write_text(_LAUNCH_DOTENV, encoding="utf-8")
    (agent_dir / ".env").write_text(_AGENT_DOTENV, encoding="utf-8")
    monkeypatch.chdir(launch)
    return launch, agent_dir


def _load_dotenv_in_a_child(*paths: Path) -> dict[str, str | None]:
    """What a process with this environment gets from ``load_dotenv(path)`` for each of ``paths``, in order."""
    script = (
        "import json, os, sys\n"
        "from dotenv import load_dotenv\n"
        "for path in sys.argv[2:]:\n"
        "    load_dotenv(path)\n"
        "print(json.dumps({key: os.environ.get(key) for key in sys.argv[1].split(',')}))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script, ",".join(_DOTENV_KEYS), *map(str, paths)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return json.loads(out.stdout)


class TestDotenvIsReadAsTheChildReadsIt:
    """A value the launcher passes on pre-empts the child's own ``load_dotenv``, so it must be the value that
    ``load_dotenv`` would have set: python-dotenv's parsing, and its interpolation without ``override``."""

    def test_the_child_env_is_what_load_dotenv_gives(self, tmp_path, monkeypatch) -> None:
        launch, agent_dir = _dotenv_files(tmp_path, monkeypatch)
        agent = agent_dir / "demo.py"
        agent.write_text("agent = None\n", encoding="utf-8")
        expected = _load_dotenv_in_a_child(launch / ".env", agent_dir / ".env")
        env = _Spawner()._spawn(monkeypatch, agent)["env"]  # patches ``subprocess.Popen``
        assert {key: env.get(key) for key in _DOTENV_KEYS} == expected
        assert env["PG_KEY"] == "sk-abc"
        assert env["PG_URL"] == "https://api.example/v1"
        assert env["PG_FROM_LAUNCH"] == "https://launch.example/x"
        assert env["PG_OWN"] == "sk-abc-own"
        assert env["PG_DEFAULT"] == "fallback"
        assert env["PG_ML"] == "a\nb"
        assert env["PG_EMPTY"] == ""
        assert "PG_BARE" not in env
        # What is already set wins, in the value and in what ``${...}`` sees.
        assert env["PG_SHARED"] == env["PG_SEES_SHARED"] == "from-launch"
        assert env["PG_SET"] == env["PG_SEES_SET"] == "from-process"
        # Each line is read in file order, against the lines above it.
        assert env["PG_PATH"] == "/a:/b"
        assert (env["PG_A"], env["PG_B"]) == ("2", "1")

    @pytest.mark.parametrize("disabled", ["1", "True", "t", "yes", "Y", "0", "off", ""])
    def test_python_dotenv_disabled_folds_nothing_as_load_dotenv_loads_nothing(
        self, tmp_path, monkeypatch, disabled: str
    ) -> None:
        launch, agent_dir = _dotenv_files(tmp_path, monkeypatch)
        monkeypatch.setenv("PYTHON_DOTENV_DISABLED", disabled)
        agent = agent_dir / "demo.py"
        agent.write_text("agent = None\n", encoding="utf-8")
        expected = _load_dotenv_in_a_child(launch / ".env", agent_dir / ".env")
        env = _Spawner()._spawn(monkeypatch, agent)["env"]
        assert {key: env.get(key) for key in _DOTENV_KEYS} == expected
        assert ("PG_KEY" in env) is (disabled.casefold() not in ("1", "true", "t", "yes", "y"))

    def test_livekit_creds_read_the_files_the_same_way(self, tmp_path, monkeypatch) -> None:
        for name in _LIVEKIT_ENV:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("PG_LK_HOST", "lk.example")
        launch, agent_dir = tmp_path / "launch", tmp_path / "agent"
        launch.mkdir()
        agent_dir.mkdir()
        (launch / ".env").write_text("export LIVEKIT_API_KEY=k  # dev key\nPG_LK_SECRET='s'\n", encoding="utf-8")
        (agent_dir / ".env").write_text(
            "TIMBAL_LIVEKIT_URL=wss://${PG_LK_HOST}\nLIVEKIT_API_SECRET=${PG_LK_SECRET}\n", encoding="utf-8"
        )
        assert livekit_creds(agent_dir, launch_dir=launch) == ("wss://lk.example", "k", "s")


class _Spawner:
    def _agent(self, tmp_path, extras: tuple[str, ...] | None = None, *, lock: bool = True):
        """``agent/demo.py`` under ``tmp_path``. With ``extras``, ``tmp_path`` is its project."""
        if extras is not None:
            _project(tmp_path, extras, lock=lock)
        agent = tmp_path / "agent" / "demo.py"
        agent.parent.mkdir()
        agent.write_text("agent = None\n", encoding="utf-8")
        return agent

    def _spawn(self, monkeypatch, agent, *, transport: str = "ws", uv: str | None = "/usr/bin/uv") -> dict:
        captured: dict = {}

        def fake_popen(cmd, cwd=None, env=None, **kwargs):
            captured["env"] = env
            captured["cwd"] = cwd
            captured["cmd"] = cmd
            captured["stderr"] = kwargs.get("stderr")
            return _FakeProc()

        monkeypatch.setattr("timbal.server.playground.shutil.which", lambda _: uv)
        monkeypatch.setattr("timbal.server.playground.subprocess.Popen", fake_popen)
        child = ChildServer()
        child.spawn(f"{agent}::agent", port=59999, transport=transport)
        child.stop()
        return captured


class TestSpawnLoadsLaunchDotenv(_Spawner):
    """Play folds the launch-cwd ``.env`` into the child — that's the path
    that was dropping LIVEKIT_* when the agent file lived in ``examples/``."""

    def test_cwd_env_reaches_the_child(self, tmp_path, monkeypatch) -> None:
        for n in _LIVEKIT_ENV:
            monkeypatch.delenv(n, raising=False)
        monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
        launch = tmp_path / "launch"
        launch.mkdir()
        (launch / ".env").write_text("ELEVENLABS_API_KEY=from-cwd\n", encoding="utf-8")
        monkeypatch.chdir(launch)
        captured = self._spawn(monkeypatch, self._agent(tmp_path))
        assert captured["env"]["ELEVENLABS_API_KEY"] == "from-cwd"

    def test_process_env_wins_over_cwd_env(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("ELEVENLABS_API_KEY", "from-process")
        launch = tmp_path / "launch"
        launch.mkdir()
        (launch / ".env").write_text("ELEVENLABS_API_KEY=from-cwd\n", encoding="utf-8")
        monkeypatch.chdir(launch)
        captured = self._spawn(monkeypatch, self._agent(tmp_path))
        assert captured["env"]["ELEVENLABS_API_KEY"] == "from-process"

    def test_livekit_spawn_reads_launch_cwd_env(self, tmp_path, monkeypatch) -> None:
        """The exact failure: agent in ``examples/``, keys in the repo-root ``.env``."""
        for n in _LIVEKIT_ENV:
            monkeypatch.delenv(n, raising=False)
        launch = tmp_path / "launch"
        launch.mkdir()
        (launch / ".env").write_text(
            "TIMBAL_LIVEKIT_URL=wss://lk.timbal.ai\nLIVEKIT_API_KEY=k\nLIVEKIT_API_SECRET=s\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(launch)
        captured = self._spawn(monkeypatch, self._agent(tmp_path, _REPO_EXTRAS), transport="livekit")
        assert captured["env"]["TIMBAL_LIVEKIT_URL"] == "wss://lk.timbal.ai"
        assert captured["env"]["TIMBAL_LIVEKIT_TOKEN"]
        assert captured["env"]["TIMBAL_VOICE_TRANSPORT"] == "livekit"
        cmd = captured["cmd"]
        assert "--frozen" in cmd
        assert cmd[cmd.index("--extra") :][:6] == [
            "--extra",
            "server",
            "--extra",
            "voice",
            "--extra",
            "voice-livekit",
        ]
        assert cmd[cmd.index("python") : cmd.index("python") + 3] == ["python", "-u", "-m"]
        assert captured["env"]["PYTHONUNBUFFERED"] == "1"
        assert captured["stderr"] is subprocess.STDOUT


def _venv(folder: Path, layout: tuple[str, ...] | None = None) -> Path:
    """A ``.venv`` in ``folder`` with an interpreter file where ``layout`` puts it (default: where this platform's
    virtual environments keep it, ``Scripts/python.exe`` on Windows)."""
    python = folder.joinpath(".venv", *(layout or playground._VENV_PYTHON))
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    return python


def _workspace(root: Path, body: str) -> Path:
    """A workspace root with ``body`` as its ``[tool.uv.workspace]`` table and a lock; returns ``packages/app``."""
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "root"\nversion = "0.1.0"\n\n[tool.uv.workspace]\n{body}\n', encoding="utf-8"
    )
    (root / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    member = root / "packages" / "app"
    member.mkdir(parents=True)
    _project(member, ("server", "voice"), lock=False)
    return member


class TestSpawnRunsTheAgentsEnvironment(_Spawner):
    """The child runs in the agent's own environment whenever it has one, with ``--extra`` flags only for the
    extras its project declares.

    A uv project with a lock (beside it, or at the root of the workspace it belongs to) runs under
    ``uv run --frozen``. Otherwise the nearest ``.venv`` runs it, and only an agent with neither runs on the
    launcher's own interpreter.
    """

    @pytest.fixture(autouse=True)
    def _no_active_venv(self, monkeypatch) -> None:
        monkeypatch.delenv("VIRTUAL_ENV", raising=False)
        for name, value in _LIVEKIT_CREDS:
            monkeypatch.setenv(name, value)

    @staticmethod
    def _uv(cmd: list[str], *extras: str) -> None:
        flags = [part for extra in extras for part in ("--extra", extra)]
        assert cmd[: cmd.index("python") + 5] == ["uv", "run", "--frozen", *flags, "python", *_SERVER_ARGS]

    @staticmethod
    def _python(cmd: list[str], python: Path | str) -> None:
        assert cmd[0] == str(python)
        assert cmd[1:5] == _SERVER_ARGS
        assert "uv" not in cmd and "--frozen" not in cmd and "--extra" not in cmd

    def test_an_agent_with_no_environment_runs_on_the_launcher_interpreter(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path)
        captured = self._spawn(monkeypatch, agent, uv=None)
        self._python(captured["cmd"], sys.executable)
        assert captured["cmd"][5] == f"{agent.resolve()}::agent"
        assert captured["cwd"] == agent.resolve().parent

    @pytest.mark.parametrize("where", ["agent folder", "parent folder"])
    def test_an_agent_with_a_venv_and_no_project_runs_on_that_venv(self, tmp_path, monkeypatch, where: str) -> None:
        """A pip layout. ``uv run`` outside a project used this ``.venv`` too."""
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path)
        python = _venv(agent.parent if where == "agent folder" else tmp_path)
        self._python(self._spawn(monkeypatch, agent, uv=None)["cmd"], python.resolve())

    def test_the_venv_interpreter_is_run_by_its_own_path(self, tmp_path, monkeypatch) -> None:
        """A venv's ``python`` is a link to the base interpreter, which run by the link target sees no venv."""
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path)
        python = agent.parent.joinpath(".venv", *playground._VENV_PYTHON)
        python.parent.mkdir(parents=True)
        try:
            python.symlink_to(sys.executable)
        except OSError as error:  # Windows without the symlink privilege
            pytest.skip(f"cannot create a symlink here: {error}")
        assert self._spawn(monkeypatch, agent)["cmd"][0] == str(python.parent.resolve() / python.name)

    def test_a_windows_venv_runs_its_scripts_interpreter(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("timbal.server.playground._VENV_PYTHON", ("Scripts", "python.exe"))
        agent = self._agent(tmp_path)
        _venv(agent.parent, ("bin", "python"))
        python = agent.parent / ".venv" / "Scripts" / "python.exe"
        python.parent.mkdir()
        python.write_text("", encoding="utf-8")
        self._python(self._spawn(monkeypatch, agent)["cmd"], python.resolve())

    def test_a_project_without_a_lock_runs_on_its_venv(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path, _REPO_EXTRAS, lock=False)
        python = _venv(tmp_path)
        self._python(self._spawn(monkeypatch, agent)["cmd"], python.resolve())

    @pytest.mark.parametrize("transport", ["ws", "livekit"])
    def test_a_locked_project_that_declares_no_extras_runs_under_uv_without_them(
        self, tmp_path, monkeypatch, transport: str
    ) -> None:
        """The ``timbal create`` template: it depends on ``timbal[all]`` and declares no extras of its own."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nname = "app"\nversion = "0.1.0"\ndependencies = ["timbal[all]"]\n', encoding="utf-8"
        )
        (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        _venv(tmp_path)
        self._uv(self._spawn(monkeypatch, self._agent(tmp_path), transport=transport)["cmd"])

    def test_extras_are_named_only_where_the_project_declares_them(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path, ("server", "voice", "dev"))
        self._uv(self._spawn(monkeypatch, agent, transport="livekit")["cmd"], "server", "voice")

    def test_a_locked_project_with_the_extras_runs_under_uv(self, tmp_path, monkeypatch) -> None:
        """What ``--frozen`` and the extras were added for. Extra names compare normalized."""
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path, ("Server", "voice", "voice_livekit"))
        self._uv(self._spawn(monkeypatch, agent)["cmd"], "server", "voice")
        self._uv(self._spawn(monkeypatch, agent, transport="livekit")["cmd"], "server", "voice", "voice-livekit")

    @pytest.mark.parametrize(
        "members", ['["packages/*"]', '["packages/app"]', '["./packages/app/"]', '["packages/**/app"]']
    )
    def test_a_workspace_member_runs_under_uv_with_the_root_lock(self, tmp_path, monkeypatch, members: str) -> None:
        monkeypatch.chdir(tmp_path)
        member = _workspace(tmp_path, f"members = {members}")
        agent = member / "agent.py"
        agent.write_text("agent = None\n", encoding="utf-8")
        self._uv(self._spawn(monkeypatch, agent)["cmd"], "server", "voice")

    @pytest.mark.parametrize(
        "body",
        [
            'members = ["libs/*"]',
            'members = ["packages/*"]\nexclude = ["packages/app"]',
            "members = []",
        ],
    )
    def test_a_project_that_is_not_a_workspace_member_needs_its_own_lock(
        self, tmp_path, monkeypatch, body: str
    ) -> None:
        """uv treats it as a project of its own, and ``--frozen`` fails without a lock beside it."""
        monkeypatch.chdir(tmp_path)
        member = _workspace(tmp_path, body)
        agent = member / "agent.py"
        agent.write_text("agent = None\n", encoding="utf-8")
        python = _venv(member)
        self._python(self._spawn(monkeypatch, agent)["cmd"], python.resolve())

    def test_a_pyproject_between_the_project_and_the_workspace_root_ends_the_search(
        self, tmp_path, monkeypatch
    ) -> None:
        """uv stops at the first ``pyproject.toml`` above the project, workspace table or not."""
        monkeypatch.chdir(tmp_path)
        member = _workspace(tmp_path, 'members = ["packages/*"]')
        (tmp_path / "packages" / "pyproject.toml").write_text("[tool.ruff]\nline-length = 100\n", encoding="utf-8")
        agent = member / "agent.py"
        agent.write_text("agent = None\n", encoding="utf-8")
        self._python(self._spawn(monkeypatch, agent)["cmd"], sys.executable)

    @pytest.mark.parametrize(
        ("where", "content"),
        [
            ("project", b"\xff\xfe[project]\n"),
            ("project", b"[project\n"),
            ("project", b'project = "x"\n'),
            ("project", b'[project]\nname = "a"\noptional-dependencies = ["server"]\n'),
            ("root", b"\xff\xfe[tool.uv.workspace]\n"),
            ("root", b"tool = 3\n"),
            ("root", b"[tool.uv]\nworkspace = 3\n"),
            ("root", b'[tool.uv.workspace]\nmembers = "packages/*"\n'),
            ("root", b"[tool.uv.workspace]\nmembers = [1, 2]\n"),
        ],
    )
    def test_an_unreadable_or_odd_pyproject_never_fails_the_spawn(
        self, tmp_path, monkeypatch, where: str, content: bytes
    ) -> None:
        """A file uv would reject is uv's to report in the child log, not a 400 from the launcher."""
        monkeypatch.chdir(tmp_path)
        member = tmp_path / "packages" / "app"
        member.mkdir(parents=True)
        agent = member / "agent.py"
        agent.write_text("agent = None\n", encoding="utf-8")
        if where == "project":
            (member / "pyproject.toml").write_bytes(content)
            (member / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        else:
            (tmp_path / "pyproject.toml").write_bytes(content)
            (tmp_path / "uv.lock").write_text("version = 1\n", encoding="utf-8")
            _project(member, ("server",), lock=False)
        cmd = self._spawn(monkeypatch, agent)["cmd"]
        assert cmd[cmd.index("-u") :][:4] == _SERVER_ARGS

    def test_a_locked_project_without_uv_runs_on_its_venv(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path, _REPO_EXTRAS)
        python = _venv(tmp_path)
        self._python(self._spawn(monkeypatch, agent, uv=None)["cmd"], python.resolve())

    def test_a_locked_project_with_neither_uv_nor_a_venv_still_needs_uv(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path, _REPO_EXTRAS)
        monkeypatch.setattr("timbal.server.playground.shutil.which", lambda _: None)
        with pytest.raises(ValueError, match="'uv' was not found"):
            ChildServer().spawn(f"{agent}::agent", port=59999)

    def test_this_repository_s_examples_run_under_uv(self, monkeypatch) -> None:
        monkeypatch.chdir(ROOT)
        captured = self._spawn(monkeypatch, ROOT / "examples" / "voice_support_demo.py")
        self._uv(captured["cmd"], "server", "voice")
        assert captured["cwd"] == ROOT / "examples"

    @pytest.mark.parametrize("layout", ["no environment", "venv", "locked project"])
    def test_the_agent_env_reaches_every_child_under_the_launch_env(self, tmp_path, monkeypatch, layout: str) -> None:
        """``uv run`` loads no ``.env``, and the child's ``load_dotenv`` looks above the timbal package it imports."""
        monkeypatch.delenv("TIMBAL_PG_TEST_SHARED", raising=False)
        monkeypatch.delenv("TIMBAL_PG_TEST_AGENT", raising=False)
        launch = tmp_path / "launch"
        launch.mkdir()
        (launch / ".env").write_text("TIMBAL_PG_TEST_SHARED=from-launch\n", encoding="utf-8")
        monkeypatch.chdir(launch)
        agent = self._agent(tmp_path, _REPO_EXTRAS if layout == "locked project" else None)
        if layout == "venv":
            _venv(agent.parent)
        (agent.parent / ".env").write_text(
            "TIMBAL_PG_TEST_SHARED=from-agent\nTIMBAL_PG_TEST_AGENT=from-agent\n", encoding="utf-8"
        )
        captured = self._spawn(monkeypatch, agent)
        assert (captured["cmd"][0] == "uv") is (layout == "locked project")
        assert captured["env"]["TIMBAL_PG_TEST_SHARED"] == "from-launch"
        assert captured["env"]["TIMBAL_PG_TEST_AGENT"] == "from-agent"


def test_reader_streams_redacted_events_and_keeps_errors(capsys) -> None:
    class _Proc:
        stdout = iter(
            [
                "voice_livekit_joined url=wss://secret.example token=eyJhbGciOiJIUzI1NiJ9.eyJyb29tIjoicGcifQ.sig\n",
                "Traceback (most recent call last):\n",
                "RuntimeError: boom\n",
                "turn_interruption_truncation heard_chars=12 generated_chars=80\n",
                "dg_flux_session_started\n",
            ]
        )

    ChildServer()._reader(_Proc())  # type: ignore[arg-type]
    err = capsys.readouterr().err
    assert "voice_livekit_joined" in err
    assert "turn_interruption_truncation" in err
    assert "dg_flux_session_started" in err
    assert "RuntimeError: boom" in err
    assert "secret.example" not in err
    assert "eyJ" not in err


def test_python_u_emits_a_line_before_the_process_exits() -> None:
    proc = subprocess.Popen(  # noqa: S603
        [sys.executable, "-u", "-c", "import time; print('dg_flux_session_started'); time.sleep(30)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        line = proc.stdout.readline() if proc.stdout is not None else ""
    finally:
        proc.kill()
        proc.wait(timeout=5)
    assert "dg_flux_session_started" in line
