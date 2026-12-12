"""Duplex acceptance gate.

The live provider run is ``integration`` and stays out of the default pytest
invocation. Everything else checks the analyzer and the opt-in switch with no
network.
"""

from __future__ import annotations

import array
import asyncio
import importlib.util
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location("accept_duplex", ROOT / "benchmarks" / "voice" / "accept_duplex.py")
assert _SPEC and _SPEC.loader
accept = importlib.util.module_from_spec(_SPEC)
sys.modules["accept_duplex"] = accept
_SPEC.loader.exec_module(accept)


def _tone(secs: float, amplitude: int = 8000, freq: float = 440.0) -> bytes:
    n = int(accept.SAMPLE_RATE * secs)
    samples = array.array("h")
    for i in range(n):
        samples.append(int(amplitude * math.sin(2 * math.pi * freq * i / accept.SAMPLE_RATE)))
    return samples.tobytes()


def test_speech_regions_split_on_silence() -> None:
    silence = b"\x00" * accept.BYTES_PER_SECOND
    pcm = _tone(0.4) + silence + _tone(0.4)
    assert accept.speech_regions(silence) == []
    regions = accept.speech_regions(pcm)
    assert len(regions) == 2
    assert regions[0]["dur_secs"] >= 0.3
    assert regions[1]["start_secs"] > 1.0
    assert accept.pcm_rms(silence) == 0.0
    assert accept.pcm_rms(_tone(0.2)) > accept.SPEECH_RMS


def test_farewell_count_is_one_spoken_goodbye() -> None:
    assert accept.farewell_count("Goodbye.") == 1
    assert accept.farewell_count("Goodbye. Goodbye.") == 2
    assert accept.farewell_count("Sure, go ahead.") == 0
    assert accept.farewell_count("Bye bye.") == 0


def test_acceptance_is_opt_in_and_names_missing_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(accept.ACCEPTANCE_FLAG, raising=False)
    reason = accept.acceptance_skip_reason()
    assert reason is not None
    assert accept.ACCEPTANCE_FLAG in reason
    monkeypatch.setenv(accept.ACCEPTANCE_FLAG, "1")
    assert accept.acceptance_skip_reason() is None
    for name in accept.PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    assert accept.missing_provider_keys() == list(accept.PROVIDER_KEYS)


def test_alright_checker_rejects_a_cancelled_hangup_and_a_second_goodbye() -> None:
    base = {
        "providers": {"stt": "DeepgramFluxSTT", "tts": "ElevenLabsStreamTTS", "llm": accept.LLM_MODEL},
        "execution": "live_network",
        "timeouts": [],
        "errors": [],
        "ended": True,
        "ended_t": 6.0,
        "last_audio_t": 4.0,
        "playhead_shortfall_secs": 0.0,
        "schedule_lag_secs": 0.0,
        "fillers": [],
        "partials": [{"text": "Al", "kind": "pending", "t": 5.1}],
        "assistant_spoken": "Goodbye.",
        "audio": {"regions": [{"dur_secs": 0.8}]},
        "tool_log": [{"tool": "end_call", "phase": "exit", "ok": True, "t": 5.5}],
    }
    assert accept._check_alright(dict(base)) == []
    cancelled = dict(base)
    cancelled["tool_log"] = [{"tool": "end_call", "phase": "exit", "ok": False, "t": 5.5}]
    assert any("cancelled" in item for item in accept._check_alright(cancelled))
    doubled = dict(base)
    doubled["assistant_spoken"] = "Goodbye. Goodbye."
    doubled["audio"] = {"regions": [{"dur_secs": 0.8}, {"dur_secs": 0.7}]}
    problems = accept._check_alright(doubled)
    assert any("farewell count" in item for item in problems)
    assert not any("audible span" in item or "energy" in item for item in problems)


def test_pcm_energy_does_not_decide_what_was_said() -> None:
    """Two loud spans are not two goodbyes. The text events are."""
    report = {
        "providers": {"stt": "DeepgramFluxSTT", "tts": "ElevenLabsStreamTTS", "llm": accept.LLM_MODEL},
        "execution": "live_network",
        "timeouts": [],
        "errors": [],
        "ended": True,
        "ended_t": 6.0,
        "last_audio_t": 4.0,
        "playhead_shortfall_secs": 0.0,
        "schedule_lag_secs": 0.0,
        "fillers": [],
        "partials": [],
        "assistant_spoken": "Goodbye.",
        "audio": {"regions": [{"dur_secs": 0.4}, {"dur_secs": 0.5}]},
        "tool_log": [{"tool": "end_call", "phase": "exit", "ok": True, "t": 5.5}],
        "marks": {},
    }
    assert accept._check_alright(report) == []
    assert report["outcomes"]["energy_regions_are_not_words"] is True


def test_hangup_checker_rejects_filler_and_early_disconnect() -> None:
    report = {
        "providers": {"stt": "DeepgramFluxSTT", "tts": "ElevenLabsStreamTTS", "llm": accept.LLM_MODEL},
        "execution": "live_network",
        "timeouts": [],
        "errors": [],
        "ended": True,
        "ended_t": 3.0,
        "last_audio_t": 4.5,
        "playhead_shortfall_secs": 0.8,
        "schedule_lag_secs": 0.8,
        "fillers": [{"text": "One moment.", "t": 1.2}],
        "partials": [],
        "assistant_spoken": "Goodbye.",
        "audio": {"regions": [{"dur_secs": 0.8}]},
        "tool_log": [{"tool": "end_call", "phase": "exit", "ok": True, "t": 2.0}],
    }
    problems = accept._check_alright(report)
    assert any("filler" in item for item in problems)
    assert any("still scheduled" in item for item in problems)


def _live(**fields: Any) -> dict[str, Any]:
    """A scenario report from the live stack, with ``fields`` over it."""
    return {
        "providers": {"stt": "DeepgramFluxSTT", "tts": "ElevenLabsStreamTTS", "llm": accept.LLM_MODEL},
        "execution": "live_network",
        "timeouts": [],
        "errors": [],
        **fields,
    }


def _realtime_audio(state: Any, secs: float, rate: float = 0.9) -> None:
    """Agent audio arriving at ``rate`` × realtime for ``secs``."""
    state.audio.extend(b"\x01\x00" * int(secs * accept.SAMPLE_RATE * rate))


def _commit(state: Any, text: str) -> None:
    accept.observe(accept.TranscriptCommitted(text=text), state, SimpleNamespace())


def _interrupt(state: Any) -> None:
    accept.observe(accept.SessionInterrupted(heard_text="Once"), state, SimpleNamespace(on_interrupted=lambda: None))


class _Clock:
    """``time.monotonic`` for the script: it moves only when the script sleeps or a hook calls ``tick``."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def tick(self, secs: float) -> None:
        self.now += secs


Hook = Callable[[Any, Callable[[float], None]], None]


async def _barge_report(monkeypatch: pytest.MonkeyPatch, *, barge: Hook, watch: Hook) -> dict[str, Any]:
    """Run ``_script_barge`` on a fake clock.

    ``barge`` runs while the script waits for the interrupt after "Stop." (it has to interrupt), ``watch``
    while it then watches the agent's audio. Both get the state and ``tick`` to move the clock between events.
    The report holds what ``_run_call`` copies from the call state for ``_check_barge``.
    """
    clock = _Clock()
    monkeypatch.setattr(accept, "time", SimpleNamespace(monotonic=clock.monotonic))
    state = accept.CallState(name="barge_in", t0=clock.now)
    state.audio.extend(b"\x01\x00" * 8000)
    feeder = accept.PacedFeeder()
    feeder.stop()
    pending = [barge, watch]

    class _Playback:
        reads = 0

        @property
        def played_ms(self) -> float:
            self.reads += 1
            return 0.0 if self.reads == 1 else 1000.0

    async def sleep(secs: float) -> None:
        until = clock.now + secs
        if pending and (pending[0] is barge or secs >= 0.5):
            pending.pop(0)(state, clock.tick)
        clock.now = max(clock.now, until)

    monkeypatch.setattr(accept, "asyncio", SimpleNamespace(sleep=sleep))
    clips = {"Tell me a long story about a train.": accept.SILENCE_FRAME, "Stop.": accept.SILENCE_FRAME}
    await accept._script_barge(clips, state, feeder, _Playback(), None)
    return _live(
        interrupts=state.interrupts,
        audio={"bytes": len(state.audio)},
        commits=state.commits,
        marks={key: round(value - state.t0, 3) for key, value in state.marks.items()},
        extra=state.extra,
        timeouts=state.timeouts,
    )


def _just_interrupt(state: Any, tick: Callable[[float], None]) -> None:
    del tick
    _interrupt(state)


class TestBargeInSettles:
    """From the barge-in's interrupt until the reply to it may start, the cut reply sends a frame or two at most."""

    async def test_audio_still_arriving_after_the_interrupt_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Just under realtime used to pass: the cap was one second of audio per second."""

        def watch(state: Any, tick: Callable[[float], None]) -> None:
            del tick
            _realtime_audio(state, 1.6)

        report = await _barge_report(monkeypatch, barge=_just_interrupt, watch=watch)
        assert any("kept emitting" in item for item in accept._check_barge(report))

    async def test_a_reply_committed_before_the_settle_does_not_hide_the_leak(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The likely live order: Flux commits "Stop." ~0.3 s after the cut, before the old 0.6 s settle, and the
        cut reply keeps streaming. Its audio between the interrupt and that commit is the leak."""

        def barge(state: Any, tick: Callable[[float], None]) -> None:
            _interrupt(state)
            tick(0.3)
            _realtime_audio(state, 0.3, rate=1.5)
            _commit(state, "Stop.")

        def watch(state: Any, tick: Callable[[float], None]) -> None:
            del tick
            _realtime_audio(state, 1.6, rate=1.5)

        report = await _barge_report(monkeypatch, barge=barge, watch=watch)
        failures = accept._check_barge(report)
        assert any("kept emitting" in item for item in failures), failures

    async def test_a_frame_or_two_in_flight_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def watch(state: Any, tick: Callable[[float], None]) -> None:
            del tick
            state.audio.extend(b"\x01\x00" * accept.FRAME_BYTES)

        report = await _barge_report(monkeypatch, barge=_just_interrupt, watch=watch)
        assert accept._check_barge(report) == []
        assert report["outcomes"]["audio_after_interrupt"] == 2 * accept.FRAME_BYTES

    async def test_the_reply_to_stop_is_not_counted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def watch(state: Any, tick: Callable[[float], None]) -> None:
            tick(0.4)
            _commit(state, "Stop.")
            _realtime_audio(state, 0.5, rate=1.0)

        report = await _barge_report(monkeypatch, barge=_just_interrupt, watch=watch)
        assert accept._check_barge(report) == []
        assert report["outcomes"]["audio_after_interrupt"] == 0
        assert report["outcomes"]["measured_secs"] >= accept.MIN_MEASURED_SECS

    async def test_the_cut_reply_still_counts_before_the_reply_commit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def watch(state: Any, tick: Callable[[float], None]) -> None:
            tick(0.3)
            _realtime_audio(state, 0.3)
            _commit(state, "Stop.")
            _realtime_audio(state, 0.5, rate=1.0)

        report = await _barge_report(monkeypatch, barge=_just_interrupt, watch=watch)
        assert any("kept emitting" in item for item in accept._check_barge(report))

    @pytest.mark.parametrize("commit_first", [True, False])
    async def test_a_reply_committed_with_the_interrupt_is_not_measured(
        self, monkeypatch: pytest.MonkeyPatch, commit_first: bool
    ) -> None:
        """Interrupted at the commit (no partial cut it): no window is left that the reply cannot fill."""

        def barge(state: Any, tick: Callable[[float], None]) -> None:
            if commit_first:
                _commit(state, "Stop.")
            _interrupt(state)
            if not commit_first:
                tick(0.01)
                _commit(state, "Stop.")

        def watch(state: Any, tick: Callable[[float], None]) -> None:
            del tick
            _realtime_audio(state, 1.6, rate=1.5)

        report = await _barge_report(monkeypatch, barge=barge, watch=watch)
        failures = accept._check_barge(report)
        assert any("not measured" in item for item in failures), failures
        assert not any("kept emitting" in item for item in failures)

    def test_an_unmeasured_window_fails(self) -> None:
        report = _live(interrupts=[{"t": 1.0}], audio={"bytes": 9000}, commits=[], marks={}, extra={})
        [failure] = [item for item in accept._check_barge(report) if "not measured" in item]
        assert "None" not in failure


class _ToolSession:
    """``VoiceSession`` for ``_run_call``: starts a tool and leaves it running. ``close()`` cancels it."""

    def __init__(self, tool: Callable[[], Any]) -> None:
        self.stt = self.tts = None
        self.playback = SimpleNamespace(on_playback_ack=lambda _ms: None)
        self.closed = False
        self._tool = tool
        self._task: asyncio.Task[Any] | None = None
        self._ended = asyncio.Event()

    async def run(self, _frames: Any):
        yield accept.SessionStarted()
        self._task = asyncio.create_task(self._tool())
        await self._ended.wait()
        yield accept.SessionEnded()

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._ended.set()


class TestToolBargeCancel:
    """Only a cancel the barge-in caused counts, not the one closing the session writes."""

    async def test_a_cancel_written_by_teardown_fails(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The barge-in cancels nothing here. ``session.close()`` does, after the script stopped waiting."""
        log: list[dict[str, Any]] = []
        session = _ToolSession(accept._slow_tool(log)[0])
        monkeypatch.setattr(accept, "_session", lambda _agent, **_kwargs: session)

        async def script(state: Any, feeder: Any, playback: Any, session: Any) -> None:
            del feeder, playback, session
            await accept._wait(lambda: bool(state.tool_events("check_order", "enter")), 5, "enter", state)
            state.marks["barge_start"] = time.monotonic()
            state.interrupts.append({"heard_text": None, "t": round(time.monotonic() - state.t0, 3)})

        report = await accept._run_call(
            "tool_interrupted", None, script, tool_log=log, hangup_grace=None, out_dir=tmp_path, timeout=10
        )
        assert [item["phase"] for item in report["tool_log"]] == ["enter", "cancelled"]
        failures = accept._check_tool_barge(report)
        assert any("not by the barge-in" in item for item in failures), failures
        assert report["marks"]["teardown"] <= report["tool_log"][-1]["t"]

    @staticmethod
    def _report(*cancels: float, teardown: float | None = 6.0, ended: float | None = 6.1) -> dict[str, Any]:
        marks: dict[str, float] = {"barge_start": 3.0}
        if teardown is not None:
            marks["teardown"] = teardown
        log = [{"tool": "check_order", "phase": "enter", "t": 2.0}]
        log += [{"tool": "check_order", "phase": "cancelled", "t": t} for t in cancels]
        return _live(
            tool_log=log,
            marks=marks,
            ended=ended is not None,
            ended_t=ended,
            script_finished=True,
            interrupts=[{"t": 3.3}],
            assistant_spoken="",
        )

    def test_a_cancel_after_the_barge_in_and_before_teardown_passes(self) -> None:
        assert accept._check_tool_barge(self._report(3.4)) == []

    def test_a_cancel_before_the_barge_in_fails(self) -> None:
        assert any("barge-in" in item for item in accept._check_tool_barge(self._report(2.5)))

    def test_a_session_that_ended_on_its_own_ends_the_window(self) -> None:
        """A cancel at the session's own end is not the barge-in's either."""
        failures = accept._check_tool_barge(self._report(5.0, teardown=6.0, ended=5.0))
        assert any("not by the barge-in" in item for item in failures)

    def test_no_teardown_time_fails(self) -> None:
        failures = accept._check_tool_barge(self._report(3.4, teardown=None, ended=None))
        assert "teardown time was not recorded" in failures


@pytest.mark.integration
async def test_provider_duplex_acceptance(tmp_path: Path) -> None:
    """Real Flux + gpt-5.4-mini + ElevenLabs. Not part of the default run."""
    reason = accept.acceptance_skip_reason()
    if reason:
        pytest.skip(reason)
    missing = accept.missing_provider_keys()
    if missing:
        pytest.fail(f"{accept.ACCEPTANCE_FLAG}=1 but missing {', '.join(missing)}")
    report = await accept.run_acceptance(tmp_path)
    assert report["passed"], report["failures"]
    assert report["listening"] is False
    for scenario in report["scenarios"]:
        assert scenario["execution"] == "live_network"
        assert scenario["providers"]["llm"] == "openai/gpt-5.4-mini"
