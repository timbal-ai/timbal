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


class TestSpawnPicksTheInterpreter(_Spawner):
    """``uv run --frozen --extra …`` only for a locked project that declares those extras.

    Anywhere else ``uv`` fails on the unknown extras or on ``--frozen`` without a lock, so the
    child runs on the launcher's own interpreter and its installed timbal.
    """

    def _assert_interpreter(self, cmd: list[str]) -> None:
        assert cmd[0] == sys.executable
        assert cmd[1:5] == _SERVER_ARGS
        assert "uv" not in cmd and "--frozen" not in cmd and "--extra" not in cmd

    def test_an_agent_outside_any_project_runs_without_uv(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path)
        captured = self._spawn(monkeypatch, agent, uv=None)
        self._assert_interpreter(captured["cmd"])
        assert captured["cmd"][5] == f"{agent.resolve()}::agent"
        assert captured["cwd"] == agent.resolve().parent

    @pytest.mark.parametrize("transport", ["ws", "livekit"])
    def test_a_project_without_these_extras_runs_on_the_launcher_interpreter(
        self, tmp_path, monkeypatch, transport: str
    ) -> None:
        monkeypatch.chdir(tmp_path)
        for name, value in _LIVEKIT_CREDS:
            monkeypatch.setenv(name, value)
        captured = self._spawn(monkeypatch, self._agent(tmp_path, ("dev",)), transport=transport)
        self._assert_interpreter(captured["cmd"])

    def test_a_project_without_a_lock_runs_on_the_launcher_interpreter(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        captured = self._spawn(monkeypatch, self._agent(tmp_path, _REPO_EXTRAS, lock=False))
        self._assert_interpreter(captured["cmd"])

    def test_livekit_needs_the_livekit_extra_too(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        for name, value in _LIVEKIT_CREDS:
            monkeypatch.setenv(name, value)
        agent = self._agent(tmp_path, ("server", "voice"))
        self._assert_interpreter(self._spawn(monkeypatch, agent, transport="livekit")["cmd"])
        ws = self._spawn(monkeypatch, agent, transport="ws")["cmd"]
        assert ws[: ws.index("python")] == ["uv", "run", "--frozen", "--extra", "server", "--extra", "voice"]

    def test_a_locked_project_with_the_extras_runs_under_uv(self, tmp_path, monkeypatch) -> None:
        """What ``--frozen`` and the extras were added for. Extra names compare normalized."""
        monkeypatch.chdir(tmp_path)
        for name, value in _LIVEKIT_CREDS:
            monkeypatch.setenv(name, value)
        agent = self._agent(tmp_path, ("Server", "voice", "voice_livekit"))
        ws = self._spawn(monkeypatch, agent)["cmd"]
        assert ws[: ws.index("python") + 5] == [
            "uv",
            "run",
            "--frozen",
            "--extra",
            "server",
            "--extra",
            "voice",
            "python",
            *_SERVER_ARGS,
        ]
        livekit = self._spawn(monkeypatch, agent, transport="livekit")["cmd"]
        assert livekit[: livekit.index("python")] == [
            "uv",
            "run",
            "--frozen",
            "--extra",
            "server",
            "--extra",
            "voice",
            "--extra",
            "voice-livekit",
        ]

    def test_a_locked_project_with_the_extras_still_needs_uv(self, tmp_path, monkeypatch) -> None:
        monkeypatch.chdir(tmp_path)
        agent = self._agent(tmp_path, _REPO_EXTRAS)
        monkeypatch.setattr("timbal.server.playground.shutil.which", lambda _: None)
        with pytest.raises(ValueError, match="'uv' was not found"):
            ChildServer().spawn(f"{agent}::agent", port=59999)

    def test_this_repository_s_examples_run_under_uv(self, monkeypatch) -> None:
        monkeypatch.chdir(ROOT)
        captured = self._spawn(monkeypatch, ROOT / "examples" / "voice_support_demo.py")
        cmd = captured["cmd"]
        assert cmd[: cmd.index("python")] == ["uv", "run", "--frozen", "--extra", "server", "--extra", "voice"]
        assert captured["cwd"] == ROOT / "examples"

    def test_an_interpreter_child_gets_the_agent_env_under_the_launch_env(self, tmp_path, monkeypatch) -> None:
        """Under uv the child's ``load_dotenv`` finds the project's ``.env``. Here it would not."""
        monkeypatch.delenv("TIMBAL_PG_TEST_SHARED", raising=False)
        monkeypatch.delenv("TIMBAL_PG_TEST_AGENT", raising=False)
        launch = tmp_path / "launch"
        launch.mkdir()
        (launch / ".env").write_text("TIMBAL_PG_TEST_SHARED=from-launch\n", encoding="utf-8")
        monkeypatch.chdir(launch)
        agent = self._agent(tmp_path)
        (agent.parent / ".env").write_text(
            "TIMBAL_PG_TEST_SHARED=from-agent\nTIMBAL_PG_TEST_AGENT=from-agent\n", encoding="utf-8"
        )
        env = self._spawn(monkeypatch, agent)["env"]
        assert env["TIMBAL_PG_TEST_SHARED"] == "from-launch"
        assert env["TIMBAL_PG_TEST_AGENT"] == "from-agent"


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
