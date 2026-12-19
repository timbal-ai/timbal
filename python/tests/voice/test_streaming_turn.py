"""turn-1-mini read while the pause grows: ``turn_detector="local_streaming"``.

The stream, the endpointer's any-time loop, the detector's decisions and the session's early hold release, with
fakes for the model (no onnxruntime). ``TIMBAL_TURN_MINI_PATH`` pointing at ``turn-1-mini.step.onnx`` also runs the
real graph.
"""
# ruff: noqa: ARG002, ARG005

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace

import numpy as np
import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.voice import AudioInputConfig, TranscriptEvent, VadEndpointer, VoiceSession, turn_mini
from timbal.voice.eou import AudioEouModel
from timbal.voice.metrics import TurnMetricsEvent
from timbal.voice.turn_detection import (
    CommitAction,
    StreamingAudioTurnDetector,
    TurnState,
    resolve_turn_detector,
)
from timbal.voice.turn_mini import FRAME, STEP, TurnMiniModel, TurnMiniStream, _LinearResampler

from .test_endpointing import EndpointSTT, FakeVad, _SilentTTS


async def _until(cond: Callable[[], bool], timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached before the deadline")
        await asyncio.sleep(0.005)


def _state(**overrides) -> TurnState:
    defaults = dict(
        assistant_active=False,
        audio_playing=False,
        assistant_text="",
        active_user_text="",
        seconds_since_turn_start=10.0,
        seconds_since_last_commit=10.0,
        partials_since_last_commit=2,
        holding=False,
    )
    defaults.update(overrides)
    return TurnState(**defaults)


def _pcm(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes()


# ---------------------------------------------------------------------------
# Resampler and stream
# ---------------------------------------------------------------------------


class TestLinearResampler:
    @pytest.mark.parametrize("src", [8_000, 24_000, 44_100, 48_000])
    def test_chunks_match_one_call(self, src: int) -> None:
        x = np.sin(np.arange(src) / 7.0).astype(np.float32)
        whole = _LinearResampler(src, 16_000)(x)
        rs = _LinearResampler(src, 16_000)
        cuts = [0, 1, 17, 320, 5_000, src]
        parts = np.concatenate([rs(x[a:b]) for a, b in zip(cuts, cuts[1:], strict=False)])
        assert len(parts) == len(whole)
        np.testing.assert_allclose(parts, whole, atol=1e-6)
        assert abs(len(whole) - 16_000) <= 1

    @pytest.mark.parametrize("stride", [2, 3, 6])
    def test_integer_downsampling_preserves_filter_and_phase(self, stride: int) -> None:
        rate = 16_000 * stride
        resample = _LinearResampler(rate, 16_000)
        reference = _LinearResampler(rate, 16_000)
        signal = np.random.default_rng(42).standard_normal(4097).astype(np.float32)
        # Some chunks end before the next output, and only the filter sees those samples.
        chunks = np.split(signal, [1, 2, 3, 4, 17, 319, 320, 960, 1024, 2047])
        filtered = np.concatenate([reference._low_pass(chunk) for chunk in chunks])
        actual = np.concatenate([resample(chunk) for chunk in chunks])
        np.testing.assert_array_equal(actual, filtered[::stride])

    def test_identity_at_16k(self) -> None:
        x = np.arange(10, dtype=np.float32)
        assert _LinearResampler(16_000, 16_000)(x) is x

    @staticmethod
    def _rms_after(freq: float, src: int) -> float:
        t = np.arange(src) / src
        y = _LinearResampler(src, 16_000)(np.sin(2 * np.pi * freq * t).astype(np.float32))
        return float(np.sqrt(np.mean(y[200:-200] ** 2)))

    @pytest.mark.parametrize("src", [44_100, 48_000])
    def test_downsampling_does_not_fold_high_frequencies_into_the_model_band(self, src: int) -> None:
        passed = self._rms_after(1_000, src)
        assert passed == pytest.approx(np.sqrt(0.5), rel=0.02)  # speech band untouched
        # 12-20 kHz would fold to 0-4 kHz at 16 kHz, the band turn-1-mini keeps.
        for freq in (12_500, 15_000, 19_000):
            assert self._rms_after(freq, src) < passed * 10 ** (-40 / 20)


class FakeStepModel:
    """P(end) of each 20 ms frame = its mean |amplitude|; the state counts steps."""

    def __init__(self) -> None:
        self.steps: list[float] = []

    def zero_state(self) -> dict[str, np.ndarray]:
        return {"state_n": np.zeros(1, np.float32)}

    def step(self, audio: np.ndarray, state: dict[str, np.ndarray]):
        self.steps.append(float(state["state_n"][0]))
        probs = np.abs(audio.reshape(STEP // FRAME, FRAME)).mean(1).astype(np.float32)
        return probs, {"state_n": state["state_n"] + 1}


class TestTurnMiniStream:
    async def test_steps_run_in_order_and_score_the_last_frame(self) -> None:
        model = FakeStepModel()
        stream = TurnMiniStream(model, 16_000)
        level = np.repeat(np.linspace(0.05, 0.6, 20), STEP // 8)  # 2.5 steps, rising per frame
        for a, b in ((0, 1_000), (1_000, 4_000), (4_000, len(level))):
            stream.push(_pcm(level[a:b]))
        await _until(lambda: len(model.steps) == 2 and stream._drain is not None and stream._drain.done())
        assert model.steps == [0.0, 1.0]  # each step got the previous one's state
        assert stream.score() == pytest.approx(level[2 * STEP - 1], abs=1e-3)
        await stream.close()

    async def test_score_now_reads_the_partial_step_without_advancing(self) -> None:
        model = FakeStepModel()
        stream = TurnMiniStream(model, 16_000)
        audio = np.full(STEP + 3 * FRAME + 100, 0.2, np.float32)
        audio[STEP:] = 0.7
        stream.push(_pcm(audio))
        await _until(lambda: stream.score() is not None and stream._drain.done())
        state_before = stream._state
        p = await stream.score_now()
        assert p == pytest.approx(0.7, abs=1e-3)  # the third frame of the partial step
        assert stream._state is state_before and len(stream._buf) == 3 * FRAME + 100
        await stream.close()

    async def test_a_step_that_lands_during_a_peek_is_read_instead(self) -> None:
        # The peek reads the partial step padded with silence. A step on the real samples that lands meanwhile heard
        # those frames and what came after them (the caller resuming): its reading wins.
        class PeekBlocks(FakeStepModel):
            def __init__(self) -> None:
                super().__init__()
                self.block = False
                self.entered = threading.Event()
                self.release = threading.Event()

            def step(self, audio, state):
                if self.block and not self.entered.is_set():
                    self.entered.set()
                    self.release.wait(5.0)
                return super().step(audio, state)

        model = PeekBlocks()
        stream = TurnMiniStream(model, 16_000)
        stream.push(_pcm(np.full(STEP, 0.2)))
        await _until(lambda: stream.score() is not None and stream._drain.done())
        stream.push(_pcm(np.full(3 * FRAME, 0.1)))  # the pause so far: a partial step
        state = stream._state
        model.block = True
        peek = asyncio.create_task(stream.score_now())
        try:
            await _until(model.entered.is_set)
            model.block = False
            stream.push(_pcm(np.full(STEP - 3 * FRAME, 0.9)))  # the caller resumes: a full step to run
            await _until(lambda: stream._state is not state)
        finally:
            model.release.set()
        p = await asyncio.wait_for(peek, 5.0)
        assert p == pytest.approx(0.9, abs=1e-3)  # the landed step's last frame, not the padded peek's 0.1
        await stream.close()

    async def test_a_stream_closed_during_a_peek_reads_nothing(self) -> None:
        class PeekBlocks(FakeStepModel):
            def __init__(self) -> None:
                super().__init__()
                self.block = False
                self.entered = threading.Event()
                self.release = threading.Event()

            def step(self, audio, state):
                if self.block and not self.entered.is_set():
                    self.entered.set()
                    self.release.wait(5.0)
                return super().step(audio, state)

        model = PeekBlocks()
        stream = TurnMiniStream(model, 16_000)
        stream.push(_pcm(np.full(STEP, 0.2)))
        await _until(lambda: stream.score() is not None and stream._drain.done())
        stream.push(_pcm(np.full(3 * FRAME, 0.1)))
        model.block = True
        peek = asyncio.create_task(stream.score_now())
        try:
            await _until(model.entered.is_set)
            await stream.close()
        finally:
            model.release.set()
        assert await asyncio.wait_for(peek, 5.0) is None  # not the last step's 0.2: the stream is gone

    async def test_falling_behind_drops_the_backlog_and_starts_over(self) -> None:
        class Stuck(FakeStepModel):
            """The first step blocks until released (a starved executor)."""

            def __init__(self) -> None:
                super().__init__()
                self.release = threading.Event()
                self.entered = threading.Event()

            def step(self, audio, state):
                if not self.steps:
                    self.entered.set()
                    self.release.wait(5.0)
                return super().step(audio, state)

        model = Stuck()
        stream = TurnMiniStream(model, 16_000)
        stream._max_buf = 3 * STEP
        stream.push(_pcm(np.full(STEP, 0.1)))
        await _until(model.entered.is_set)
        stream.push(_pcm(np.full(3 * STEP, 0.1)))  # past the limit while the first step is stuck
        assert stream.available and stream.score() is None and len(stream._buf) == 0
        stream.push(_pcm(np.full(STEP, 0.4)))  # new audio after the reset
        model.release.set()
        await _until(lambda: stream.score() is not None and stream._drain.done())
        # The stuck step's result was thrown away; the new audio was stepped from a fresh state.
        assert model.steps == [0.0, 0.0]
        assert stream.score() == pytest.approx(0.4, abs=1e-3)
        await stream.close()

    async def test_a_failed_step_starts_over_and_three_in_a_row_turn_it_off(self) -> None:
        class Failing(FakeStepModel):
            fail = 1

            def step(self, audio, state):
                if Failing.fail > 0:
                    Failing.fail -= 1
                    raise RuntimeError("onnx says no")
                return super().step(audio, state)

        model = Failing()
        stream = TurnMiniStream(model, 16_000)
        stream.push(_pcm(np.full(STEP, 0.1)))
        await _until(lambda: model.fail == 0 and stream._drain.done())
        assert stream.available and stream.score() is None  # one failure: the audio is dropped, not the model
        stream.push(_pcm(np.full(STEP, 0.3)))
        await _until(lambda: stream.score() is not None)
        assert stream.score() == pytest.approx(0.3, abs=1e-3)
        Failing.fail = 3
        for _ in range(3):
            stream.push(_pcm(np.full(STEP, 0.3)))
            await _until(lambda: stream._drain.done())
        assert not stream.available

    async def test_a_score_of_audio_long_gone_is_not_read(self) -> None:
        class Stuck(FakeStepModel):
            def __init__(self) -> None:
                super().__init__()
                self.release = threading.Event()
                self.entered = threading.Event()

            def step(self, audio, state):
                if len(self.steps) == 1:  # the second step blocks: a starved executor
                    self.entered.set()
                    self.release.wait(5.0)
                return super().step(audio, state)

        model = Stuck()
        stream = TurnMiniStream(model, 16_000)
        stream.push(_pcm(np.full(STEP, 0.7)))
        await _until(lambda: stream.score() is not None)
        stream.push(_pcm(np.full(STEP, 0.1)))
        await _until(model.entered.is_set)
        assert stream.score() == pytest.approx(0.7, abs=1e-3)  # one step behind: still the latest reading
        stream.push(_pcm(np.full(3 * STEP, 0.1)))
        assert stream.score() is None and await stream.score_now() is None  # seconds behind: says nothing
        model.release.set()
        await _until(lambda: stream._drain.done())
        assert stream.score() == pytest.approx(0.1, abs=1e-3)
        await stream.close()

    async def test_a_step_that_fails_on_dropped_audio_counts_for_nothing(self) -> None:
        class Failing(FakeStepModel):
            def __init__(self) -> None:
                super().__init__()
                self.release = threading.Event()
                self.entered = threading.Event()

            def step(self, audio, state):
                self.entered.set()
                self.release.wait(5.0)
                raise RuntimeError("onnx says no")

        model = Failing()
        stream = TurnMiniStream(model, 16_000)
        stream.push(_pcm(np.full(STEP, 0.1)))
        await _until(model.entered.is_set)
        stream._start_over()  # fell behind while the step was out
        model.release.set()
        await _until(lambda: stream._drain.done())
        assert stream._step_errors == 0 and stream.available
        await stream.close()

    async def test_a_read_across_a_reset_says_nothing(self) -> None:
        model = FakeStepModel()
        stream = TurnMiniStream(model, 16_000)
        stream.push(_pcm(np.full(STEP + 4 * FRAME, 0.5)))
        await _until(lambda: stream.score() is not None and stream._drain.done())
        entered, release = threading.Event(), threading.Event()
        step = model.step

        def slow(audio, state):
            entered.set()
            release.wait(5.0)
            return step(audio, state)

        model.step = slow
        read = asyncio.create_task(stream.score_now())
        await _until(entered.is_set)
        stream._start_over()  # fell behind while the read was out
        release.set()
        assert await read is None
        await stream.close()

    @pytest.mark.parametrize("rate", [16_000, 48_000])
    def test_odd_length_chunks_keep_the_samples_aligned(self, rate: int) -> None:
        pcm = _pcm(np.linspace(-0.5, 0.5, 1_001))
        whole, split = TurnMiniStream(FakeStepModel(), rate), TurnMiniStream(FakeStepModel(), rate)
        whole.push(pcm)
        for a, b in ((0, 3), (3, 4), (4, 1_001), (1_001, len(pcm))):
            split.push(pcm[a:b])
        np.testing.assert_array_equal(split._buf, whole._buf)

    def test_fired_latch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = TurnMiniStream(FakeStepModel(), 16_000)
        stream.mark_fired(0.8)
        assert stream.take_fired() == 0.8
        assert stream.take_fired() is None
        stream.mark_fired(0.8)
        stream.clear_fired()
        assert stream.take_fired() is None
        # A score older than the commit round trip belongs to a pause whose commit never came back to be decided.
        monkeypatch.setattr(turn_mini, "FIRED_TTL_SECS", -1.0)
        stream.mark_fired(0.8)
        assert stream.take_fired() is None

    async def test_close_does_not_swallow_its_callers_cancellation(self) -> None:
        model = FakeStepModel()
        release = threading.Event()
        model.step = lambda audio, state: (release.wait(5.0), FakeStepModel.step(model, audio, state))[1]
        stream = TurnMiniStream(model, 16_000)
        stream.push(_pcm(np.full(STEP, 0.1)))
        await _until(lambda: stream._drain is not None)
        closer = asyncio.create_task(stream.close())
        await asyncio.sleep(0)
        closer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closer
        release.set()


class TestTurnMiniDownload:
    @pytest.fixture
    def hub(self, monkeypatch: pytest.MonkeyPatch, tmp_path):
        """A hub cache without symlinks (Windows by default): the snapshot file is a copy, made only when missing."""
        import hashlib

        import huggingface_hub
        from huggingface_hub.errors import LocalEntryNotFoundError

        snapshot = tmp_path / "snapshot" / "turn-1-mini.step.onnx"
        state = SimpleNamespace(calls=[], served=b"good", snapshot=snapshot)
        monkeypatch.setattr(turn_mini, "SHA256", hashlib.sha256(b"good").hexdigest())

        def cache(content: bytes) -> None:
            snapshot.parent.mkdir(exist_ok=True)
            snapshot.write_bytes(content)

        state.cache = cache

        def fake(*, local_files_only=False, force_download=False, **_):
            state.calls.append(("cache" if local_files_only else "fetch", force_download))
            if local_files_only:
                if not snapshot.exists():
                    raise LocalEntryNotFoundError("not cached")
                return str(snapshot)
            if snapshot.exists() and not force_download:
                return str(snapshot)
            blob = tmp_path / "blob"
            blob.write_bytes(state.served)
            if not snapshot.exists():
                cache(blob.read_bytes())
            return str(snapshot)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
        return state

    def test_a_good_cached_copy_is_used(self, hub) -> None:
        hub.cache(b"good")
        turn_mini._download()
        assert hub.calls == [("cache", False)]

    def test_a_missing_copy_is_fetched(self, hub) -> None:
        turn_mini._download()
        assert hub.calls == [("cache", False), ("fetch", False)]

    def test_a_corrupt_cached_copy_is_fetched_again(self, hub) -> None:
        hub.cache(b"go")  # cut short
        turn_mini._download()
        assert hub.calls == [("cache", False), ("fetch", True)]
        assert hub.snapshot.read_bytes() == b"good"
        hub.calls.clear()
        turn_mini._download()  # the next load uses the good copy
        assert hub.calls == [("cache", False)]

    def test_a_bad_download_still_fails(self, hub) -> None:
        hub.served = b"tampered"
        with pytest.raises(RuntimeError, match="pinned checksum"):
            turn_mini._download()


class TestTurnMiniModelLoad:
    async def test_a_failed_load_is_not_retried_by_every_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        attempts = []

        def failing(path: str):
            attempts.append(path)
            raise OSError("no such file")

        monkeypatch.setattr(turn_mini, "_load_session", failing)
        model = TurnMiniModel("/nonexistent.onnx")
        for _ in range(3):
            with pytest.raises(Exception, match="no such file"):
                await model.start(sample_rate=16_000)
        assert len(attempts) == 1
        monkeypatch.setattr(turn_mini, "LOAD_RETRY_SECS", -1.0)
        with pytest.raises(OSError):
            await model.start(sample_rate=16_000)
        assert len(attempts) == 2


# ---------------------------------------------------------------------------
# Endpointer: the pause read again and again
# ---------------------------------------------------------------------------


class FakePolicy:
    anytime_threshold = 0.5
    anytime_min_silence_secs = 0.15
    anytime_max_silence_secs = 0.4
    anytime_poll_secs = 0.02

    def __init__(self, scores: Callable[[int], float | None]) -> None:
        self.scores = scores
        self.reads: list[float] = []
        self.fired: float | None = None
        self.cleared = 0

    async def anytime_score(self) -> float | None:
        self.reads.append(time.monotonic())
        return self.scores(len(self.reads))

    def anytime_fired(self, p: float) -> None:
        self.fired = p

    def anytime_clear(self) -> None:
        self.cleared += 1
        self.fired = None


class _Rec:
    def __init__(self, p_text: float | None = None) -> None:
        self.p_text = p_text
        self.score_calls = 0
        self.commits: list[float] = []
        self.allow = True
        self.on_score_calls: list[tuple[float, bool]] = []

    async def on_score(self, p: float, text_incomplete: bool) -> None:
        self.on_score_calls.append((p, text_incomplete))

    async def score(self) -> float | None:
        self.score_calls += 1
        return 0.99

    async def text_score(self) -> float | None:
        return self.p_text

    async def commit(self) -> None:
        self.commits.append(time.monotonic())

    def should_commit(self) -> bool:
        return self.allow


STOP = 0.064  # two FakeVad frames


async def _anytime(policy: FakePolicy, rec: _Rec, **knobs) -> VadEndpointer:
    ep = VadEndpointer(
        FakeVad(),
        stop_silence_secs=STOP,
        min_speech_secs=0.064,
        min_delay_secs=0.0,
        max_delay_secs=0.05,
        min_commit_interval_secs=0.0,
        **knobs,
    )
    ep.bind(
        score=rec.score,
        commit=rec.commit,
        should_commit=rec.should_commit,
        text_score=rec.text_score,
        on_score=rec.on_score,
    )
    await ep.start(sample_rate=16_000)
    ep.attach_anytime(policy)
    ep.push(b"SSS")
    ep.push(b"\x00\x00")
    return ep


class TestAnytimeEndpointer:
    async def test_confident_pause_commits_at_the_floor_not_before(self) -> None:
        policy, rec = FakePolicy(lambda n: 0.9), _Rec()
        ep = await _anytime(policy, rec)
        await _until(lambda: len(rec.commits) == 1)
        assert rec.commits[0] - policy.reads[0] >= policy.anytime_min_silence_secs - STOP - 0.005
        assert policy.fired == 0.9
        assert rec.score_calls == 0  # the delay map was not used
        await ep.close()

    async def test_score_that_crosses_later_ends_the_pause_then(self) -> None:
        # On Windows a 20 ms poll can wake after 15.6 ms, putting the sixth read before the silence floor.
        # Let the score rise one poll past the floor and require a commit on the first read that sees it.
        def score(_: int) -> float:
            return 0.8 if policy.reads[-1] >= policy.reads[0] + delay else 0.1

        policy, rec = FakePolicy(score), _Rec()
        delay = policy.anytime_min_silence_secs - STOP + policy.anytime_poll_secs
        ep = await _anytime(policy, rec)
        try:
            await _until(lambda: len(rec.commits) == 1)
            assert policy.fired == 0.8
            assert policy.reads[-2] < policy.reads[0] + delay <= policy.reads[-1]
            assert rec.on_score_calls == []
        finally:
            await ep.close()

    async def test_no_crossing_commits_at_the_cap_unfired(self) -> None:
        policy, rec = FakePolicy(lambda n: 0.1), _Rec()
        ep = await _anytime(policy, rec)
        await _until(lambda: len(rec.commits) == 1)
        assert rec.commits[0] - policy.reads[0] >= policy.anytime_max_silence_secs - STOP - 0.005
        assert policy.fired is None
        await ep.close()

    async def test_incomplete_text_raises_the_floor(self) -> None:
        policy, rec = FakePolicy(lambda n: 0.9), _Rec(p_text=0.1)
        ep = await _anytime(policy, rec, text_incomplete_delay_secs=0.3)
        await _until(lambda: len(rec.commits) == 1)
        # As the delay map: the delay counts from the stop, so the floor is stop + delay of silence.
        assert rec.commits[0] - policy.reads[0] >= 0.3 - 0.005
        assert rec.on_score_calls == []  # a mid-thought transcript is not a likely end: no early reply
        await ep.close()

    async def test_patience_floor_holds_a_confident_pause(self) -> None:
        policy, rec = FakePolicy(lambda n: 0.9), _Rec()
        ep = VadEndpointer(FakeVad(), stop_silence_secs=STOP, min_speech_secs=0.064, min_commit_interval_secs=0.0)
        ep.bind(score=rec.score, commit=rec.commit, should_commit=rec.should_commit)
        await ep.start(sample_rate=16_000)
        ep.attach_anytime(policy)
        ep.patience_floor_secs = 0.35
        ep.push(b"SSS")
        ep.push(b"\x00\x00")
        await _until(lambda: len(rec.commits) == 1)
        assert rec.commits[0] - policy.reads[0] >= 0.35 - 0.005
        await ep.close()

    async def test_a_commit_that_fails_clears_the_latch(self) -> None:
        # The score is latched before the commit goes out. A commit that raises sent nothing for it to decide: the
        # next transcript is judged as any other.
        class Failing(_Rec):
            async def commit(self) -> None:
                self.commits.append(time.monotonic())
                raise RuntimeError("socket closed")

        policy, rec = FakePolicy(lambda n: 0.9), Failing()
        ep = await _anytime(policy, rec)
        await _until(lambda: len(rec.commits) == 1)
        await _until(lambda: policy.fired is None)  # latched at 0.9 before the commit, cleared when it failed
        await ep.close()

    async def test_resumed_speech_cancels_the_pause_and_clears_the_latch(self) -> None:
        policy, rec = FakePolicy(lambda n: 0.1), _Rec()
        ep = await _anytime(policy, rec)
        policy.anytime_max_silence_secs = 5.0
        await _until(lambda: len(policy.reads) >= 2)
        ep.push(b"SS")
        await _until(lambda: ep._pending is None)
        assert policy.cleared >= 1
        assert rec.commits == []
        await ep.close()

    async def test_an_early_crossing_starts_a_speculative_reply_once(self) -> None:
        policy, rec = FakePolicy(lambda n: 0.9), _Rec()
        ep = await _anytime(policy, rec)
        await _until(lambda: len(rec.commits) == 1)
        assert rec.on_score_calls == [(0.9, False)]
        assert rec.on_score_calls and len(policy.reads) > 1  # it came before the floor, not with the commit
        await ep.close()

    async def test_a_slow_speculative_start_is_not_followed_by_a_needless_wait(self) -> None:
        class Slow(_Rec):
            async def on_score(self, p: float, text_incomplete: bool) -> None:
                await super().on_score(p, text_incomplete)
                await asyncio.sleep(0.25)  # starting the reply took past the floor (0.15 s)

        policy, rec = FakePolicy(lambda n: 0.9), Slow()
        ep = await _anytime(policy, rec)
        await _until(lambda: len(rec.commits) == 1)
        assert len(policy.reads) == 1  # the pause was measured again: past the floor, ended on the score in hand
        await ep.close()

    async def test_a_stream_that_stops_reading_hands_the_pause_to_the_delay_map(self) -> None:
        policy, rec = FakePolicy(lambda n: 0.2 if n == 1 else None), _Rec()
        ep = await _anytime(policy, rec)
        await _until(lambda: len(rec.commits) == 1)
        assert rec.score_calls == 1  # the delay map scored it, not a commit at the cap on no score
        await ep.close()

    async def test_each_pause_starts_without_the_last_ones_score(self) -> None:
        policy, rec = FakePolicy(lambda n: 0.1), _Rec()
        policy.fired = 0.9  # left over from a pause whose commit was decided elsewhere
        ep = await _anytime(policy, rec)
        await _until(lambda: len(rec.commits) == 1)
        assert policy.cleared >= 1 and policy.fired is None
        await ep.close()

    async def test_a_score_whose_commit_never_went_out_is_cleared(self) -> None:
        policy, rec = FakePolicy(lambda n: 0.9), _Rec()
        original = policy.anytime_fired

        def fired_then_gate(p: float) -> None:
            original(p)
            rec.allow = False  # the session gate closes between the decision and the send

        policy.anytime_fired = fired_then_gate
        ep = await _anytime(policy, rec)
        await _until(lambda: policy.cleared >= 2)
        assert rec.commits == [] and policy.fired is None
        await ep.close()

    async def test_no_score_falls_back_to_the_delay_map(self) -> None:
        policy, rec = FakePolicy(lambda n: None), _Rec()
        ep = await _anytime(policy, rec)
        await _until(lambda: len(rec.commits) == 1)
        assert rec.score_calls == 1
        assert len(policy.reads) == 1
        await ep.close()


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class FakeStream:
    def __init__(self, p: float | None) -> None:
        self.p = p
        self.fired: float | None = None
        self.pushed = 0
        self.closed = False

    def push(self, pcm: bytes) -> None:
        self.pushed += len(pcm)

    async def score_now(self) -> float | None:
        return self.p

    def mark_fired(self, p: float) -> None:
        self.fired = p

    def clear_fired(self) -> None:
        self.fired = None

    def take_fired(self, *, answered_empty_at: float | None = None) -> float | None:
        p, self.fired = self.fired, None
        self.answered_empty_at = answered_empty_at
        return p

    async def close(self) -> None:
        self.closed = True


class FakeStreamModel(AudioEouModel):
    def __init__(self, p: float | None = 0.1) -> None:
        self.stream_obj = FakeStream(p)

    def stream(self, sample_rate: int) -> FakeStream:
        return self.stream_obj

    async def predict_complete(self, pcm: bytes, *, sample_rate: int) -> float:
        raise AssertionError("the streaming detector reads its stream, not a window")


async def _detector(p: float | None, **kwargs) -> tuple[StreamingAudioTurnDetector, FakeStream]:
    model = FakeStreamModel(p)
    det = StreamingAudioTurnDetector(audio_eou=model, **kwargs)
    await det.start(AudioInputConfig(sample_rate=16_000))
    return det, model.stream_obj


class TestStreamingAudioTurnDetector:
    async def test_the_score_that_ended_the_pause_decides_its_commit(self) -> None:
        det, stream = await _detector(0.2)
        det.anytime_fired(0.8)
        decision = await det.on_committed("I want to change my order", _state())
        assert decision.action is CommitAction.NEW_TURN
        assert stream.fired is None  # used once
        await det.close()

    async def test_a_commit_the_provider_made_by_itself_leaves_the_score_to_the_answer(self) -> None:
        det, stream = await _detector(0.2)
        det.anytime_fired(0.8)
        own = await det.on_committed("I want to change my order", _state(answers_commit_request=False))
        assert own.action is CommitAction.HOLD  # its own audio (0.2), not the score of a pause it does not answer
        assert stream.fired == 0.8
        answer = await det.on_committed("I want to change my order", _state(answers_commit_request=True))
        assert answer.action is CommitAction.NEW_TURN
        assert stream.fired is None
        await det.close()

    async def test_the_detector_passes_on_when_its_request_got_nothing(self) -> None:
        det, stream = await _detector(0.2)
        det.anytime_fired(0.8)
        await det.on_committed("I want to change my order", _state(answers_commit_request=True, empty_answer_at=12.5))
        assert stream.answered_empty_at == 12.5
        await det.close()

    async def test_unfinished_audio_holds_and_may_be_released(self) -> None:
        det, _ = await _detector(0.2)
        decision = await det.on_committed("I want to change my order", _state())
        assert decision.action is CommitAction.HOLD
        assert decision.reason == "audio_hold"
        assert decision.hold_timeout_secs == 2.25
        assert decision.release_on_audio_eou is True
        await det.close()

    async def test_a_mid_thought_transcript_keeps_its_full_hold(self) -> None:
        # Audio 0.5 must not end this turn sooner than audio 0.6 does (audio_complete_text_incomplete, not released).
        det, _ = await _detector(0.5)
        decision = await det.on_committed("I'd like to book a flight to", _state())
        assert decision.reason == "audio_hold"
        assert decision.release_on_audio_eou is False
        await det.close()

    @pytest.mark.parametrize(
        "text",
        [
            "My number is 612.",
            "Apunta el meu telèfon. Sis 612.",
            "My code is A B 7.",
            "My PIN is 4.",  # the first digit of a code given one at a time
            "The code is seven",
            "My PIN is 4, um.",
            "The code is seven, uh.",
            "Mi PIN es cuatro, eh.",
            "My account number is twelve.",  # groups said as one number
            "My number is six one two, twenty.",
            "Mi teléfono es seis doce treinta.",
            "El meu número és sis dotze.",
            "Mi código es once",
            "It's six one two, twenty-three.",
            "Mi número es seis doce, veintitrés.",
        ],
    )
    async def test_a_number_being_dictated_is_never_released(self, text: str) -> None:
        det, _ = await _detector(0.2)  # entity_patience off: the session's own entity hold is not there
        decision = await det.on_committed(text, _state())
        assert decision.action is CommitAction.HOLD
        assert decision.release_on_audio_eou is False
        await det.close()

    @pytest.mark.parametrize(
        "text",
        [
            "Send it to account 447. Sorry.",
            "I take the blue pill. No, wait.",
            "Book it for Tuesday. Actually.",
        ],
    )
    async def test_a_correction_marker_holds_as_long_whatever_the_audio_says(self, text: str) -> None:
        high, _ = await _detector(0.8)
        low, _ = await _detector(0.3)
        above = await high.on_committed(text, _state())
        below = await low.on_committed(text, _state())
        assert above.reason == below.reason == "trailing_correction_marker"
        assert below.hold_timeout_secs >= above.hold_timeout_secs
        assert not above.release_on_audio_eou and not below.release_on_audio_eou
        await high.close()
        await low.close()

    @pytest.mark.parametrize("text", ["Send it to account 447. Sorry, um.", "I take the blue pill. No, wait, uh."])
    async def test_a_filler_after_a_correction_marker_does_not_hide_it(self, text: str) -> None:
        det, _ = await _detector(0.3)
        decision = await det.on_committed(text, _state())
        assert decision.reason == "trailing_correction_marker" and decision.release_on_audio_eou is False
        await det.close()

    @pytest.mark.parametrize(
        "text",
        [
            "I want to go to the.",
            "Quiero ir a la.",
            "I need to talk to.",
            "Vull anar amb.",
            "Wait.",
            "No, wait.",
            "Hold on.",
            "Sorry, wait.",
            "Actually.",
            "One second.",
            "Send it to account 447, sorry.",
            "Un momento.",
            "A veure.",
            # Asking for time, with any tail.
            "Wait a second.",
            "Hold on a second.",
            "Hang on a sec.",
            "Just a minute.",
            "Give me a moment.",
            "Bear with me.",
            "One moment, please.",
            "Wait, please.",
            "No, no, wait a sec.",
            "Un momento, por favor.",
            "Espera, por favor.",
            "Dame un minuto.",
            "Un momentito.",
            "Un moment, si us plau.",
            "Wait, let me check my calendar.",
            "Can you hold on a second?",
            # A preamble before the thing to dictate.
            "My number is.",
            "My email is.",
            "Mi número es.",
            "Mi código postal es.",
            "El meu número és.",
            "I'm calling about.",
            "I live at.",
            "I need it by.",
            "Llamo por.",
            "Quería saber si.",
            "It's john at.",
            "john dot.",
            "Okay, so.",
            "And then.",
            "So.",
            # A request with nothing asked yet, a preamble, a spelled email or letter, a filler after a comma.
            "Can you.",
            "I'd like.",
            "Could you please.",
            "Let me.",
            "My phone number.",
            "I live in.",
            "It depends on.",
            "I think that.",
            "Where is.",
            "Who is.",
            "My email is john at gmail.",
            "juan arroba gmail.",
            "S as in Sam.",
            "S de Sevilla.",
            "Quiero ir a, este.",
            "I want to, like.",
            "I want to, you know.",
            "Send it Monday, no.",
            # Numbers said as one.
            "El código es quinientos.",
            "Mil novecientos.",
            "Trescientos cuarenta.",
            "El codi és tres-cents.",
            "Third of March, nineteen.",
            # A contracted "is", an email before its "at", a request after a greeting or a "yes".
            "My number's.",
            "My phone number's.",
            "My name's.",
            "Hi, my number's.",
            "My email is john.",
            "Yes, my email is john dot smith.",
            "Mi correo es juan.",
            "El meu correu és joan.",
            "Hi, I'd like.",
            "Yes, I need.",
            "Okay, can you.",
            "Hi, could you, please.",
            "Hola, quisiera.",
            "Sí, quiero.",
            "Bon dia, voldria.",
            "Send it to 447, sorry, no.",
            # Never an answer: a contracted modal, a pronoun with no verb, a modal after a conjunction.
            "I'd.",
            "We'll.",
            "And I would.",
            "So I could.",
            "I just.",
            "So I.",
            "And we.",
            "I'd like to, just.",
            "Can you,",
            # "On" and "in" before a date, a number or an object.
            "I ordered it on.",
            "You can reach me on.",
            "Can you call me back in.",
            "I'm calling to check on.",
            # A correction after content (digits too, or in an earlier sentence), or one announcing what follows.
            "No, I mean.",
            "Oops, scratch that.",
            "Sí, o sea.",
            "Send it to 447. Oh, sorry.",
            "Send it Monday. Uh, no.",
            "Uh, 447, no.",
            "Vale, 447, perdona.",
            "Not Monday, no.",
            "447, sorry.",
            # An answer's words after an opener are not an answer.
            "So, I would.",
            "And, we could.",
            "Also, I will.",
            "So, me.",
            "So. I would.",
            "And. I can.",
            "447, I can.",
            "Oops, no.",
            "Home, sorry.",
        ],
    )
    async def test_a_period_after_unfinished_words_is_not_releasable(self, text: str) -> None:
        det, _ = await _detector(0.2)
        decision = await det.on_committed(text, _state())
        assert decision.action is CommitAction.HOLD and decision.release_on_audio_eou is False
        await det.close()

    @pytest.mark.parametrize(
        "text",
        [
            "Thank you.",
            "That's it.",
            "I want to change my order.",
            "Gracias a ti.",
            "Here it is.",
            "Así es.",
            "Això és.",
            "Yes, it is.",
            "I'm sorry.",
            "Sorry.",
            "Sorry?",
            "Who am I speaking with?",
            "Where are you from?",
            "You know what I mean?",
            "The blue one.",
            "We're all set.",
            # Released live in the Scribe replays.
            "Perfecte, gràcies. Adeu.",
            "Això és tot. Adeu.",
            "Yes. That's right. Bye.",
            "No, never mind. Bye.",
            "Perfecto, gracias. Adiós.",
            "No, és igual. Adeu.",
            "Yes. Save it.",
            "Sí, correcte. Adeu.",
            "My email is john at gmail dot com.",
            # Common answers: a "no" after an interjection or a negative, an apology, a modal whose verb is
            # understood.
            "Uh, no.",
            "Not really, no.",
            "I don't think so, no.",
            "No, no.",
            "Bueno, no.",
            "Doncs, no.",
            "Creo que no, no.",
            "Oh, sorry.",
            "Ah, perdona.",
            "Sorry, no.",
            "I can.",
            "Yes, I will.",
            "Hi, I can.",
            "Yes. I will.",
            "We can.",
            "Just me.",
            "Sí, ho és.",
            "My email is correct.",
            "Mi correo es el mismo.",
            "My name's John.",
            "That's all, bye.",
            "Yes, please.",
            "No, thanks.",
            "Eso es todo, gracias.",
            "Això és tot, gràcies.",
            "Sí, si us plau.",
        ],
    )
    async def test_a_finished_sentence_on_a_pronoun_stays_releasable(self, text: str) -> None:
        det, _ = await _detector(0.2)
        decision = await det.on_committed(text, _state())
        assert decision.action is CommitAction.HOLD and decision.release_on_audio_eou is True
        await det.close()

    async def test_a_restart_held_onto_longer_words_is_not_releasable(self) -> None:
        # The refinement keeps the longer held words; the caller is in the middle of saying them again.
        det, _ = await _detector(0.2)
        decision = await det.on_committed(
            "I'd like to order the", _state(holding=True, active_user_text="I'd like to order the pasta, please.")
        )
        assert decision.action is CommitAction.HOLD and decision.release_on_audio_eou is False
        await det.close()

    @pytest.mark.parametrize("text", ["I would like to, um.", "My name is, uh.", "Can you, uh."])
    async def test_a_filler_period_does_not_make_a_mid_thought_releasable(self, text: str) -> None:
        det, _ = await _detector(0.2)
        decision = await det.on_committed(text, _state())
        assert decision.action is CommitAction.HOLD and decision.release_on_audio_eou is False
        await det.close()

    async def test_a_barge_in_is_decided_as_local_decides_it(self) -> None:
        text = "And also I would like to know how to change the billing address on file."
        state = _state(assistant_active=True, active_user_text="Can you check my order", partials_since_last_commit=9)
        local = resolve_turn_detector("local")
        local.audio_eou = type("A", (), {"predict_complete": None})()  # scored below, not by the window

        async def done() -> float:
            return 0.9

        local._score_commit_audio = done
        expected = await local.on_committed(text, state)
        det, _ = await _detector(0.9)
        decision = await det.on_committed(text, state)
        assert (decision.action, decision.text) == (expected.action, expected.text)
        assert decision.action is not CommitAction.CONTINUE_TURN
        await det.close()

    async def test_two_commits_decided_at_once_keep_their_own_pause_score(self, monkeypatch) -> None:
        from timbal.voice.turn_detection import HeuristicTurnDetector

        det, _ = await _detector(0.2)
        gate, entered = asyncio.Event(), asyncio.Event()
        base = HeuristicTurnDetector.on_committed

        async def slow_first(self, text, state):
            if text == "Thank you.":
                entered.set()
                await gate.wait()
            return await base(self, text, state)

        monkeypatch.setattr(HeuristicTurnDetector, "on_committed", slow_first)
        det.anytime_fired(0.9)  # the pause of "Thank you." ended on this score
        first = asyncio.create_task(det.on_committed("Thank you.", _state()))
        await asyncio.wait_for(entered.wait(), 3.0)
        await det.on_committed("um", _state())  # a second commit (stale-partial rescue) decided meanwhile
        gate.set()
        assert (await asyncio.wait_for(first, 3.0)).action is CommitAction.NEW_TURN
        await det.close()

    async def test_the_pause_score_is_spent_by_its_commit_whatever_the_decision(self) -> None:
        det, stream = await _detector(0.2)
        det.anytime_fired(0.9)
        assert (await det.on_committed("um", _state())).action is CommitAction.IGNORE
        assert stream.fired is None
        # The next commit is decided on the stream, not on the leftover 0.9.
        assert (await det.on_committed("I want to change my order", _state())).action is CommitAction.HOLD
        await det.close()

    async def test_close_still_closes_the_rest_when_the_stream_is_cancelled(self) -> None:
        det, stream = await _detector(0.2)
        closed = []

        async def cancelled() -> None:
            raise asyncio.CancelledError

        async def text_closed() -> None:
            closed.append("text")

        stream.close = cancelled
        det.fallback_text_eou.close = text_closed
        with pytest.raises(asyncio.CancelledError):
            await det.close()
        assert closed == ["text"]

    async def test_finished_text_holds_short(self) -> None:
        det, _ = await _detector(0.2)
        decision = await det.on_committed("Thank you.", _state())
        assert decision.reason == "audio_hold_text_complete"
        assert decision.hold_timeout_secs == 0.8
        assert decision.release_on_audio_eou is True
        await det.close()

    async def test_a_hold_the_text_asked_for_is_never_released_by_audio(self) -> None:
        det, _ = await _detector(0.9)
        decision = await det.on_committed("Uh, I don't know.", _state())
        assert decision.action is CommitAction.HOLD
        assert decision.reason == "audio_complete_text_incomplete"
        assert decision.release_on_audio_eou is False
        await det.close()

    async def test_no_score_yet_decides_on_the_text(self) -> None:
        det, _ = await _detector(None)
        assert (await det.on_committed("Thank you.", _state())).action is CommitAction.NEW_TURN
        held = await det.on_committed("so I was thinking about", _state())
        assert held.action is CommitAction.HOLD
        assert held.reason == "audio_short_lexical_hold"
        await det.close()

    async def test_audio_reaches_the_stream_and_a_taken_turn_clears_the_latch(self) -> None:
        det, stream = await _detector(0.2)
        det.push_audio(b"\x00\x01" * 100)
        assert stream.pushed == 200
        det.anytime_fired(0.9)
        det.caller_turn_taken()
        assert stream.fired is None
        await det.close()
        assert stream.closed

    async def test_release_needs_the_floor_and_the_threshold(self) -> None:
        det, stream = await _detector(0.9)
        assert not await det.audio_says_done(det.anytime_min_silence_secs - 0.1)
        assert await det.audio_says_done(det.anytime_min_silence_secs)
        stream.p = 0.3
        assert not await det.audio_says_done(5.0)
        await det.close()

    async def test_clone_keeps_the_knobs(self) -> None:
        det = StreamingAudioTurnDetector(
            audio_eou=FakeStreamModel(), anytime_min_silence_secs=0.7, anytime_poll_secs=0.05
        )
        clone = det.clone()
        assert isinstance(clone, StreamingAudioTurnDetector)
        assert (clone.anytime_min_silence_secs, clone.anytime_poll_secs) == (0.7, 0.05)
        assert clone.text_complete_hold_timeout_secs == 0.8
        assert clone.audio_eou is det.audio_eou

    async def test_a_failed_start_does_not_reach_later_clones(self) -> None:
        # Warmup starts the configured instance itself; every call clones it.
        class Flaky(FakeStreamModel):
            fail = True

            async def start(self, *, sample_rate: int) -> None:
                if Flaky.fail:
                    raise RuntimeError("no network at boot")

        model = Flaky(0.9)
        configured = StreamingAudioTurnDetector(audio_eou=model)
        await configured.start(AudioInputConfig(sample_rate=16_000))
        assert configured.audio_eou is None
        Flaky.fail = False
        call = configured.clone()
        await call.start(AudioInputConfig(sample_rate=16_000))
        assert call.audio_eou is model and await call.anytime_score() == 0.9
        await call.close()
        await configured.close()

    def test_a_window_scorer_is_refused(self) -> None:
        class Window(AudioEouModel):
            async def predict_complete(self, pcm: bytes, *, sample_rate: int) -> float:
                return 0.5

        with pytest.raises(TypeError, match="stream"):
            StreamingAudioTurnDetector(audio_eou=Window())

    async def test_a_model_that_cannot_load_leaves_the_text(self) -> None:
        class Broken(FakeStreamModel):
            async def start(self, *, sample_rate: int) -> None:
                raise RuntimeError("no network")

        det = StreamingAudioTurnDetector(audio_eou=Broken())
        await det.start(AudioInputConfig(sample_rate=16_000))
        assert det.audio_eou is None
        assert await det.anytime_score() is None
        assert (await det.on_committed("Thank you.", _state())).action is CommitAction.NEW_TURN
        await det.close()

    def test_resolved_by_name(self) -> None:
        assert isinstance(resolve_turn_detector("local_streaming"), StreamingAudioTurnDetector)

    def test_native_eou_stt_overrides_it(self) -> None:
        from timbal.server.voice import select_turn_detector_spec

        assert select_turn_detector_spec("local_streaming", None, stt_native_eou=True) == "provider"
        assert select_turn_detector_spec(None, "local_streaming", stt_native_eou=False) == "local_streaming"


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


async def _session(det: StreamingAudioTurnDetector, text: str, stt: EndpointSTT | None = None):
    stt = stt or EndpointSTT()
    endpointer = VadEndpointer(FakeVad(), stop_silence_secs=STOP, min_speech_secs=0.064, min_commit_interval_secs=0.0)
    session = VoiceSession(
        agent=Agent(name="t", model=TestModel(responses=["Sure thing."]), tools=[]),
        stt=stt,
        tts=_SilentTTS(),
        turn_detector=det,
        vad_endpointing=endpointer,
    )
    audio: asyncio.Queue[bytes | None] = asyncio.Queue()
    events: list = []

    async def _audio() -> AsyncIterator[bytes]:
        while (chunk := await audio.get()) is not None:
            yield chunk

    async def _consume() -> None:
        async for ev in session.run(_audio()):
            events.append(ev)

    consumer = asyncio.create_task(_consume())
    await _until(lambda: session._endpointer is not None)
    await stt.inject_partial(text)
    await audio.put(b"S" * 4)

    async def _quiet() -> None:  # the mic keeps sending silence, as a real one does
        while True:
            await audio.put(b"\x00")
            await asyncio.sleep(0.02)

    quiet = asyncio.create_task(_quiet())

    async def _stop() -> None:
        quiet.cancel()
        await stt.finish()
        await audio.put(None)
        await asyncio.wait_for(consumer, timeout=5.0)

    return session, stt, events, _stop


class TestSessionStreaming:
    async def test_a_confident_pause_ends_the_turn_without_a_hold(self) -> None:
        model = FakeStreamModel(0.9)
        det = StreamingAudioTurnDetector(
            audio_eou=model, anytime_min_silence_secs=0.15, anytime_max_silence_secs=2.0, anytime_poll_secs=0.02
        )
        session, stt, events, stop = await _session(det, "I want to change my order")
        await _until(lambda: any(isinstance(e, TurnMetricsEvent) for e in events))
        assert stt.commit_calls == 1
        assert [e.text for e in session.transcript if e.role == "user"] == ["I want to change my order"]
        await stop()

    async def test_an_unfinished_hold_ends_when_the_stream_reads_done(self) -> None:
        model = FakeStreamModel(0.1)
        det = StreamingAudioTurnDetector(
            audio_eou=model,
            anytime_min_silence_secs=0.15,
            anytime_max_silence_secs=0.3,
            anytime_poll_secs=0.02,
            hold_timeout_secs=30.0,
        )
        session, stt, events, stop = await _session(det, "I want to change my order")
        await _until(lambda: session._held_user_text is not None)
        assert session._hold_release_for == "I want to change my order"
        # The endpointer forced this commit after a pause it watched: quiet is measured from that send.
        last_speech = session._endpointer.last_speech_at()
        assert last_speech is not None and last_speech < session._hold_quiet_since <= session._commit_event_at
        model.stream_obj.p = 0.9
        # The hold is 30 s: only the release can start the turn this soon.
        await _until(lambda: any(isinstance(e, TurnMetricsEvent) for e in events), timeout=5.0)
        assert [e.text for e in session.transcript if e.role == "user"] == ["I want to change my order"]
        await stop()


class _EmptyAnswerSTT(EndpointSTT):
    """Answers a commit request with an empty commit: the transcriber had nothing to commit."""

    async def commit(self) -> None:
        self.commit_calls += 1
        self.pending_text = ""
        await self._queue.put(TranscriptEvent(type="committed", text=""))

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while (item := await self._queue.get()) is not None:
            yield item


class TestFiredLatch:
    def _stream(self) -> TurnMiniStream:
        stream = TurnMiniStream.__new__(TurnMiniStream)
        stream._fired = None
        return stream

    def test_a_score_fired_before_a_request_answered_with_nothing_decides_no_later_commit(self) -> None:
        stream = self._stream()
        stream.mark_fired(0.9)
        fired_at = stream._fired[1]
        assert stream.take_fired(answered_empty_at=fired_at + 0.05) is None  # its request got nothing back
        stream.mark_fired(0.9)
        assert stream.take_fired(answered_empty_at=stream._fired[1]) is None  # the same clock tick counts too

    def test_an_empty_answer_before_the_fire_leaves_the_score(self) -> None:
        stream = self._stream()
        stream.mark_fired(0.9)
        assert stream.take_fired(answered_empty_at=stream._fired[1] - 0.5) == 0.9
        stream.mark_fired(0.7)
        assert stream.take_fired() == 0.7


class TestEmptyAnswersAreReported:
    def test_scribe(self) -> None:
        from timbal.voice.elevenlabs import ElevenLabsRealtimeSTT

        stt = ElevenLabsRealtimeSTT()
        assert stt.last_empty_answer_at is None
        stt._empty_answer_at = 10.5
        assert stt.last_empty_answer_at == 10.5

    async def test_nova_finalize_with_no_words(self) -> None:
        from timbal.voice.deepgram import DeepgramNovaSTT

        stt = DeepgramNovaSTT(api_key="test")
        assert stt.last_empty_answer_at is None
        final = {"type": "Results", "is_final": True, "channel": {"alternatives": [{"transcript": ""}]}}
        await stt._handle_message({**final, "from_finalize": False})
        assert stt.last_empty_answer_at is None  # an empty final of its own answers no request
        before = time.monotonic()
        await stt._handle_message({**final, "from_finalize": True})
        assert stt.last_empty_answer_at is not None and stt.last_empty_answer_at >= before
        assert stt._queue.empty()

    async def test_nova_finalize_with_words_is_a_commit(self) -> None:
        from timbal.voice.deepgram import DeepgramNovaSTT

        stt = DeepgramNovaSTT(api_key="test")
        final = {"type": "Results", "is_final": True, "from_finalize": True}
        await stt._handle_message({**final, "channel": {"alternatives": [{"transcript": "hello"}]}})
        assert stt.last_empty_answer_at is None
        assert (await stt._queue.get()).type == "committed"

    async def test_openai_commit_with_nothing_to_send(self) -> None:
        from timbal.voice.openai import OpenAIRealtimeSTT

        stt = OpenAIRealtimeSTT(api_key="test")
        stt._ws, stt._closed = object(), False  # connected
        assert stt.last_empty_answer_at is None
        await stt.commit()  # no audio since the last commit
        first = stt.last_empty_answer_at
        assert first is not None
        stt._uncommitted_bytes = 10  # less than the API's 100 ms minimum
        await stt.commit()
        assert stt.last_empty_answer_at is not None and stt.last_empty_answer_at >= first

    def test_openai_empty_commit_error_and_empty_transcript(self) -> None:
        from timbal.voice.openai import OpenAIRealtimeSTT

        stt = OpenAIRealtimeSTT(api_key="test")
        stt._commit_ids.append("timbal_commit_1")
        stt._handle_message(
            {"type": "error", "error": {"code": "input_audio_buffer_commit_empty", "event_id": "timbal_commit_1"}}
        )
        first = stt.last_empty_answer_at
        assert first is not None
        stt._handle_message({"type": "input_audio_buffer.committed", "item_id": "a"})
        stt._handle_message(
            {"type": "conversation.item.input_audio_transcription.completed", "item_id": "a", "transcript": " "}
        )
        assert stt.last_empty_answer_at is not None and stt.last_empty_answer_at >= first
        assert stt._queue.empty()


class TestEmptyAnswersThatAreNot:
    def test_openai_server_vad_commit_answers_for_ours(self) -> None:
        # The server's VAD committed the pause first: our commit gets commit_empty, the server's item brings the words.
        from timbal.voice.openai import OpenAIRealtimeSTT

        stt = OpenAIRealtimeSTT(api_key="test")
        stt._handle_message({"type": "input_audio_buffer.committed", "item_id": "srv1"})
        stt._commit_ids.append("timbal_commit_1")
        stt._handle_message(
            {"type": "error", "error": {"code": "input_audio_buffer_commit_empty", "event_id": "timbal_commit_1"}}
        )
        assert stt.last_empty_answer_at is None
        stt._handle_message(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "srv1",
                "transcript": "I'd like to book a table for two.",
            }
        )
        assert stt.last_empty_answer_at is None
        assert stt._queue.get_nowait().text == "I'd like to book a table for two."

    async def test_scribe_skipping_a_request_answers_it_with_nothing(self) -> None:
        from timbal.voice.elevenlabs import ElevenLabsRealtimeSTT

        class _WS:
            async def send(self, message: str) -> None:
                raise AssertionError("a skipped commit sends nothing")

        stt = ElevenLabsRealtimeSTT()
        stt._ws = _WS()
        stt._committed_at = time.monotonic()  # Scribe just committed by itself
        await stt.commit()
        assert stt.last_empty_answer_at is not None and stt.last_empty_answer_at >= stt._committed_at
        assert stt.last_commit_requested_at is None  # the session's request matching is unchanged

    async def test_scribe_skipping_while_a_request_waits_reports_nothing(self) -> None:
        from timbal.voice.elevenlabs import ElevenLabsRealtimeSTT

        class _WS:
            async def send(self, message: str) -> None:
                raise AssertionError("a skipped commit sends nothing")

        stt = ElevenLabsRealtimeSTT()
        stt._ws = _WS()
        stt._commit_requested_at = time.monotonic()  # its answer brings this pause's words
        await stt.commit()
        assert stt.last_empty_answer_at is None
        assert stt.last_commit_requested_at == stt._commit_requested_at


class TestFiredScoreAndItsCommit:
    @pytest.mark.parametrize("mode", ["local", "provider", "local_streaming"])
    async def test_only_streaming_commits_pass_queue_timestamps(self, mode: str) -> None:
        from unittest.mock import AsyncMock

        stt = EndpointSTT()
        session = VoiceSession(
            agent=Agent(name="t", model=TestModel(responses=["Sure."]), tools=[]),
            stt=stt,
            tts=_SilentTTS(),
            turn_detector=mode,
        )
        commit = AsyncMock()
        session._handle_provider_commit = commit
        event = TranscriptEvent(type="committed", text="Hello there.")
        stt._queue.put_nowait(event)
        stt._queue.put_nowait(None)
        await asyncio.wait_for(session._process_stt_events(), timeout=3.0)
        if mode == "local_streaming":
            commit.assert_awaited_once_with(event.text, created_ns=event._created_ns)
        else:
            commit.assert_awaited_once_with(event.text)

    @pytest.mark.parametrize("text", ["", "I want to change my order"])
    def test_commit_stamp_is_local_even_with_strict_assignment(self, text: str) -> None:
        class StrictTranscript(TranscriptEvent):
            def __setattr__(self, name: str, value: object) -> None:
                if name not in type(self).model_fields:
                    raise ValueError(f"Undeclared attribute {name}")
                super().__setattr__(name, value)

        payload = {"type": "committed", "text": text}
        event = StrictTranscript.model_validate(payload)
        assert isinstance(event._created_ns, int)
        assert event.model_copy()._created_ns == event._created_ns
        assert event.model_dump(exclude_none=True) == payload
        assert event == StrictTranscript.model_validate_json(event.model_dump_json())
        assert "_created_ns" not in StrictTranscript.model_json_schema()["properties"]

    @pytest.mark.parametrize("earlier", [" ", "um"])
    @pytest.mark.parametrize("adapter_stamp", [False, True])
    async def test_a_queued_answer_does_not_consume_the_next_request(self, earlier: str, adapter_stamp: bool) -> None:
        model = FakeStreamModel(0.1)
        det = StreamingAudioTurnDetector(audio_eou=model, anytime_min_silence_secs=30.0)
        text = "I want to change my order"
        session, stt, events, stop = await _session(det, text)
        try:
            await _until(lambda: session._endpointer.last_speech_at() is not None)
            # Queue both replies before the session reads either. The audio score is low by the time the
            # second reply is read, so only the second pause's latched score can start the turn at once.
            stt.pending_text = earlier
            session.turn_detector.anytime_fired(0.7)
            await session._endpoint_commit()
            stt.pending_text = text
            session.turn_detector.anytime_fired(0.9)
            await session._endpoint_commit()
            if adapter_stamp:
                # Scribe records the send itself, slightly after the endpointer requested it.
                stt.last_commit_requested_at = session._event_stamp()
            await _until(
                lambda: session._held_user_text is not None or any(isinstance(e, TurnMetricsEvent) for e in events)
            )
            assert session._held_user_text is None
            assert [e.text for e in session.transcript if e.role == "user"] == [text]
        finally:
            await stop()

    @pytest.mark.parametrize("empty_first", [False, True])
    async def test_a_queued_commit_does_not_hide_words_since_a_later_request(self, empty_first: bool) -> None:
        text = "I want to change my order"
        det = StreamingAudioTurnDetector(audio_eou=FakeStreamModel(0.1), anytime_min_silence_secs=30.0)
        session, stt, _, stop = await _session(det, text)
        try:
            await _until(lambda: session._endpointer.last_speech_at() is not None)
            stt._queue.put_nowait(TranscriptEvent(type="committed", text="um"))
            stt.pending_text = ""
            await session._endpoint_commit()
            asked = session._endpoint_commit_sent_at
            if empty_first:
                stt._queue.put_nowait(TranscriptEvent(type="committed", text=" "))
            await stt.inject_partial("and the date")
            stt._queue.put_nowait(TranscriptEvent(type="committed", text=text))
            await _until(lambda: session._held_user_text == text)
            assert session._hold_quiet_since == (session._commit_event_at if empty_first else asked)
            assert session._hold_partial_since == asked < session._last_partial_at
        finally:
            await stop()

    async def test_a_cancelled_send_does_not_clear_a_newer_pause(self) -> None:
        finish = asyncio.Event()

        class Delayed(_Rec):
            async def commit(self) -> None:
                await super().commit()
                if len(self.commits) == 1:
                    try:
                        await asyncio.wait_for(finish.wait(), 3.0)
                    except asyncio.CancelledError:
                        await asyncio.wait_for(finish.wait(), 3.0)
                        raise

        policy, rec = FakePolicy(lambda n: 0.9), Delayed()
        ep = await _anytime(policy, rec)
        try:
            await _until(lambda: len(rec.commits) == 1)
            first = ep._pending
            ep.push(b"SSS\x00\x00")
            await _until(lambda: len(rec.commits) == 2)
            finish.set()
            await _until(first.done)
            assert policy.fired == 0.9
        finally:
            finish.set()
            await ep.close()

    async def test_a_request_answered_with_nothing_leaves_no_score(self) -> None:
        # The endpointer ended the pause on 0.9 and asked for a commit, which came back empty: that score must not
        # decide the caller's next commit.
        model = FakeStreamModel(0.9)
        det = StreamingAudioTurnDetector(
            audio_eou=model, anytime_min_silence_secs=0.15, anytime_max_silence_secs=2.0, anytime_poll_secs=0.02
        )
        fired: list[float] = []
        mark = model.stream_obj.mark_fired
        model.stream_obj.mark_fired = lambda p: (fired.append(p), mark(p))
        session, stt, events, stop = await _session(det, "I want to change my order", stt=_EmptyAnswerSTT())
        try:
            await _until(lambda: session._empty_commit_at > 0)
            assert fired == [0.9] and stt.commit_calls == 1
            assert model.stream_obj.fired is None
        finally:
            await stop()

    async def test_the_session_passes_on_the_transcribers_empty_answers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[float | None] = []
        original = StreamingAudioTurnDetector.on_committed

        async def spy(self, text, state):
            seen.append(state.empty_answer_at)
            return await original(self, text, state)

        monkeypatch.setattr(StreamingAudioTurnDetector, "on_committed", spy)
        stt = EndpointSTT()
        stt.last_empty_answer_at = 3.25  # a request Scribe answered with nothing earlier
        model = FakeStreamModel(0.9)
        det = StreamingAudioTurnDetector(
            audio_eou=model, anytime_min_silence_secs=0.15, anytime_max_silence_secs=2.0, anytime_poll_secs=0.02
        )
        session, stt, events, stop = await _session(det, "I want to change my order", stt=stt)
        try:
            await _until(lambda: len(seen) == 1)
            assert seen == [3.25]
        finally:
            await stop()

    async def test_the_session_says_whether_a_commit_answers_a_request(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[bool | None] = []
        original = StreamingAudioTurnDetector.on_committed

        async def spy(self, text, state):
            seen.append(state.answers_commit_request)
            return await original(self, text, state)

        monkeypatch.setattr(StreamingAudioTurnDetector, "on_committed", spy)
        model = FakeStreamModel(0.9)
        det = StreamingAudioTurnDetector(
            audio_eou=model, anytime_min_silence_secs=0.15, anytime_max_silence_secs=2.0, anytime_poll_secs=0.02
        )
        session, stt, events, stop = await _session(det, "I want to change my order")
        try:
            await _until(lambda: len(seen) == 1)
            assert seen == [True]  # the endpointer asked for it
            await stt._queue.put(TranscriptEvent(type="committed", text="and the address"))  # no request out
            await _until(lambda: len(seen) == 2)
            assert seen[1] is False
        finally:
            await stop()


class TestHoldReArm:
    async def test_a_repeated_caption_does_not_erase_a_continuation(self) -> None:
        text = "I want to change my order"
        model = FakeStreamModel(0.1)
        det = StreamingAudioTurnDetector(audio_eou=model, anytime_min_silence_secs=30.0, anytime_poll_secs=0.02)
        session, stt, _, stop = await _session(det, text)
        try:
            await _until(lambda: session._endpointer.last_speech_at() is not None)
            stt._queue.put_nowait(TranscriptEvent(type="committed", text=text))
            await _until(lambda: session._held_user_text == text)
            session._cancel_hold()
            await stt.inject_partial("and the date")
            await stt.inject_partial("my order")
            await _until(lambda: session._latest_partial_text == "my order")
            session.turn_detector.anytime_min_silence_secs = 0.0
            session._caller_quiet_since = lambda t: True
            model.stream_obj.p = 0.9
            assert not await asyncio.wait_for(
                session._hold_wait(0.2, True, session._hold_quiet_since, session._hold_partial_since), 2.0
            )
        finally:
            await stop()

    async def test_an_ignored_filler_does_not_reset_the_check_for_new_words(self) -> None:
        model = FakeStreamModel(0.1)
        det = StreamingAudioTurnDetector(
            audio_eou=model,
            anytime_min_silence_secs=0.15,
            anytime_max_silence_secs=0.3,
            anytime_poll_secs=0.02,
            hold_timeout_secs=0.8,
        )
        session, stt, events, stop = await _session(det, "I want to change my order")
        await _until(lambda: session._held_user_text is not None)
        assert session._hold_release_for == "I want to change my order"
        first, held_at = session._hold_partial_since, session._commit_event_at
        # "um": captioned and committed (ignored, the hold re-armed), too soft for the VAD.
        await stt.inject_partial("um")
        stt.pending_text = ""
        await stt._queue.put(TranscriptEvent(type="committed", text="um"))
        await _until(lambda: session._commit_event_at > held_at and session._hold_task is not None)
        assert session._hold_partial_since == first and session._last_partial_at > first
        t0 = time.monotonic()
        model.stream_obj.p = 0.9  # the stream reads the pause as done: the words since the commit say otherwise
        await _until(lambda: any(isinstance(e, TurnMetricsEvent) for e in events), timeout=5.0)
        assert time.monotonic() - t0 >= 0.5  # the hold ran out; a release would have ended it at once
        await stop()


class TestHoldReArmCommitOnly:
    async def test_words_that_come_as_a_commit_alone_stop_the_release(self) -> None:
        # No caption before it, too soft for the VAD, ignored: still words the caller said after the held ones.
        model = FakeStreamModel(0.1)
        det = StreamingAudioTurnDetector(
            audio_eou=model,
            anytime_min_silence_secs=0.15,
            anytime_max_silence_secs=0.3,
            anytime_poll_secs=0.02,
            hold_timeout_secs=0.8,
        )
        session, stt, events, stop = await _session(det, "I want to change my order")
        await _until(lambda: session._held_user_text is not None)
        held_at = session._commit_event_at
        stt.pending_text = ""
        await stt._queue.put(TranscriptEvent(type="committed", text="um"))
        await _until(lambda: session._commit_event_at > held_at and session._hold_task is not None)
        t0 = time.monotonic()
        model.stream_obj.p = 0.9
        await _until(lambda: any(isinstance(e, TurnMetricsEvent) for e in events), timeout=5.0)
        assert time.monotonic() - t0 >= 0.5  # the hold ran out; a release would have ended it at once
        await stop()


class TestReleaseAnchor:
    """From when the caller must have been quiet for a hold to end early: when its fragment ended."""

    @staticmethod
    def _det() -> StreamingAudioTurnDetector:
        # The endpointer never commits here: every commit below is the provider's.
        return StreamingAudioTurnDetector(
            audio_eou=FakeStreamModel(0.1), anytime_min_silence_secs=30.0, anytime_max_silence_secs=30.0
        )

    async def _provider_commit(self, stt: EndpointSTT, session, text: str) -> float:
        await _until(lambda: session._endpointer.last_speech_at() is not None)  # the VAD heard the caller
        await stt.inject_partial(text)
        sent = time.monotonic()
        stt.pending_text = ""
        await stt._queue.put(TranscriptEvent(type="committed", text=text))
        await _until(lambda: session._held_user_text is not None)
        return sent

    async def test_a_commit_the_provider_made_by_itself_counts_from_its_arrival(self) -> None:
        session, stt, events, stop = await _session(self._det(), "I want to change my order")
        await self._provider_commit(stt, session, "I want to change my order")
        assert session._hold_quiet_since == session._commit_event_at
        await stop()

    async def test_a_provider_commit_the_stream_reads_done_is_a_turn_at_once(self) -> None:
        # As ``local`` decides it on Smart Turn's score: the silence floors are the endpointer's, for its own commits.
        model = FakeStreamModel(0.1)
        det = StreamingAudioTurnDetector(
            audio_eou=model, anytime_min_silence_secs=30.0, anytime_max_silence_secs=30.0, hold_timeout_secs=30.0
        )
        session, stt, events, stop = await _session(det, "I want to change my order")
        await _until(lambda: session._endpointer.last_speech_at() is not None)
        stt.pending_text = ""
        model.stream_obj.p = 0.9
        await stt._queue.put(TranscriptEvent(type="committed", text="I want to change my order"))
        await _until(lambda: any(isinstance(e, TurnMetricsEvent) for e in events), timeout=5.0)
        assert session._hold_release_for is None  # never held
        await stop()

    async def test_a_commit_the_stt_was_asked_for_counts_from_the_request(self) -> None:
        session, stt, events, stop = await _session(self._det(), "I want to change my order")
        stt.last_commit_requested_at = time.monotonic()  # the adapter's own turn rule asked for it
        await self._provider_commit(stt, session, "I want to change my order")
        assert session._hold_quiet_since == stt.last_commit_requested_at
        await stop()

    async def test_a_request_answered_by_an_empty_commit_does_not_count(self) -> None:
        # Asked, and the STT had nothing: the next commit is the provider's own, whatever the caller said since.
        session, stt, events, stop = await _session(self._det(), "I want to change my order")
        stt.last_commit_requested_at = time.monotonic()
        stt.pending_text = ""
        await stt._queue.put(TranscriptEvent(type="committed", text=" "))  # the fake drops a bare ""
        await _until(lambda: session._empty_commit_at > stt.last_commit_requested_at)
        await self._provider_commit(stt, session, "I want to change my order")
        assert session._hold_quiet_since == session._commit_event_at
        await stop()

    async def test_words_after_a_request_an_empty_commit_may_have_answered_still_count(self) -> None:
        # The provider's own empty commit came between the request and its answer: which one answered the request
        # is not known, so words captioned since the request stop the release.
        session, stt, events, stop = await _session(self._det(), "I want to change my order")
        asked = time.monotonic()
        stt.last_commit_requested_at = session._endpoint_commit_asked_at = asked
        stt.pending_text = ""
        await stt._queue.put(TranscriptEvent(type="committed", text=" "))
        await _until(lambda: session._empty_commit_at > asked)
        await self._provider_commit(stt, session, "I want to change my order")
        assert session._hold_quiet_since == session._commit_event_at
        assert session._hold_partial_since == asked
        await stop()

    async def test_a_request_with_no_answer_in_time_does_not_count(self) -> None:
        session, stt, events, stop = await _session(self._det(), "I want to change my order")
        stt.last_commit_requested_at = time.monotonic() - VoiceSession.COMMIT_ANSWER_SECS - 0.5
        await self._provider_commit(stt, session, "I want to change my order")
        assert session._hold_quiet_since == session._commit_event_at
        await stop()

    async def test_a_request_the_adapter_skipped_does_not_count(self) -> None:
        # The endpointer asked; the adapter's record says nothing went out (too soon after the previous commit).
        session, stt, events, stop = await _session(self._det(), "I want to change my order")
        stt.last_commit_requested_at = None
        session._endpoint_commit_sent_at = time.monotonic()
        await self._provider_commit(stt, session, "I want to change my order")
        assert session._hold_quiet_since == session._commit_event_at
        await stop()

    async def test_a_request_answered_by_an_earlier_commit_does_not_count(self) -> None:
        session, stt, events, stop = await _session(self._det(), "I want to change my order")
        stt.last_commit_requested_at = 1.0  # long before the previous commit
        session._commit_event_at = 2.0
        await self._provider_commit(stt, session, "I want to change my order")
        assert session._hold_quiet_since == session._commit_event_at
        await stop()


class _HoldHost:
    """Just what VoiceSession._hold_wait reads."""

    def __init__(self, det: StreamingAudioTurnDetector) -> None:
        self.turn_detector = det
        self._assistant_audio_playing = False
        self._is_speaking = False
        self._held_user_text = self._hold_release_for = "I want to change my order"
        self._hold_more_words = False
        self._audio_hold = None
        self._greeting_speaking = self._idle_prompt_speaking = False
        self._last_partial_at = 0.0
        self._latest_partial_text = ""
        self._caller_commit_at = 0.0
        self._caller_commit_text = ""
        self.playback = SimpleNamespace(is_playing=False)
        self._tts_tasks: set = set()
        self._greeting_task = None
        self.greeting_pending = 0
        self.quiet = True
        self.frames: list[float] | None = None  # VAD speech frames, when a test plays them
        self.quiet_checks = 0
        self.silence = 1.0

    _reply_in_the_way = VoiceSession._reply_in_the_way
    _assistant_heard_speaking = VoiceSession._assistant_heard_speaking

    def _greeting_pending_bytes(self) -> int:
        return self.greeting_pending

    def _caller_quiet_since(self, t: float) -> bool:
        self.quiet_checks += 1
        if self.frames is not None:
            return sum(1 for f in self.frames if f >= t) < 2  # two frames are speech
        return self.quiet

    def _silence_since_speech(self) -> float:
        return self.silence


class TestHoldRelease:
    @pytest.mark.parametrize("speech", [True, False])
    async def test_retried_hold_checks_the_whole_pause(self, speech: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        from timbal.voice import endpointing, session

        clock = SimpleNamespace(now=1000.0)
        fake_time = SimpleNamespace(monotonic=lambda: clock.now)
        monkeypatch.setattr(endpointing, "time", fake_time)
        monkeypatch.setattr(session, "time", fake_time)
        ep = VadEndpointer(FakeVad())
        rec = _Rec()
        ep.bind(score=rec.score, commit=rec.commit, should_commit=rec.should_commit)
        await ep.start(sample_rate=16_000)
        host = _HoldHost(await self._det(0.9))
        host._endpointer = ep
        host._caller_quiet_since = VoiceSession._caller_quiet_since.__get__(host)
        try:
            anchor = clock.now
            clock.now += 0.1
            ep.push(b"SS" if speech else b"S")
            assert host._caller_quiet_since(anchor) is not speech
            # The same hold is re-armed after the VAD has pruned these frames.
            clock.now += ep._SPEECH_HISTORY_SECS + 1
            ep.push(b"\x00")
            assert await asyncio.wait_for(VoiceSession._hold_wait(host, 0.1, True, anchor), 2.0) is not speech
        finally:
            await ep.close()

    async def _det(self, p: float) -> StreamingAudioTurnDetector:
        det, _ = await _detector(p, anytime_poll_secs=0.01)
        return det

    async def test_quiet_caller_and_a_done_reading_release(self) -> None:
        host = _HoldHost(await self._det(0.9))
        t0 = time.monotonic()
        assert await VoiceSession._hold_wait(host, 5.0, True, t0) is True
        assert time.monotonic() - t0 < 1.0

    async def _assert_full_hold(self, host: _HoldHost, monkeypatch: pytest.MonkeyPatch) -> None:
        # Windows timers can wake almost a tick early. Check that the session requests the entire remaining
        # hold, keeping the event loop's own clock real for the timeout.
        start = now = 100.0

        async def advance(delay: float) -> None:
            nonlocal now
            now += delay
            await asyncio.sleep(0)

        monkeypatch.setattr("timbal.voice.session.time", SimpleNamespace(monotonic=lambda: now))
        monkeypatch.setattr("timbal.voice.session.asyncio", SimpleNamespace(**(vars(asyncio) | {"sleep": advance})))
        assert await asyncio.wait_for(VoiceSession._hold_wait(host, 0.2, True, start), 1.0) is False
        assert now - start == pytest.approx(0.2)

    async def test_speech_since_the_hold_means_no_early_release(self, monkeypatch: pytest.MonkeyPatch) -> None:
        host = _HoldHost(await self._det(0.9))
        host.quiet = False  # the caller said more; its transcript may still be on the way
        await self._assert_full_hold(host, monkeypatch)

    async def test_a_speculative_reply_on_the_held_words_does_not_hold_it_back(self) -> None:
        # Its audio waits for the hold: ending the hold is what confirms it.
        host = _HoldHost(await self._det(0.9))
        host._is_speaking, host._audio_hold = True, type("Hold", (), {"released": False})()
        assert await asyncio.wait_for(VoiceSession._hold_wait(host, 5.0, True, time.monotonic()), 1.0) is True

    @pytest.mark.parametrize(
        "flag", ["_assistant_audio_playing", "_is_speaking", "_greeting_speaking", "_idle_prompt_speaking"]
    )
    async def test_never_over_the_agents_reply(self, flag: str) -> None:
        # Audible, or still being generated (a gap between sentences, a tool call after "Let me check.").
        host = _HoldHost(await self._det(0.9))
        setattr(host, flag, True)
        task = asyncio.create_task(VoiceSession._hold_wait(host, 5.0, True, time.monotonic()))
        await asyncio.sleep(0.1)
        assert not task.done()
        setattr(host, flag, False)
        assert await asyncio.wait_for(task, 1.0) is True

    @pytest.mark.parametrize("what", ["synthesizing", "greeting_pending"])
    async def test_never_over_speech_the_caller_is_about_to_hear(self, what: str) -> None:
        # A resumed tail before its first byte, greeting audio not reached yet.
        host = _HoldHost(await self._det(0.9))
        blocker = asyncio.get_running_loop().create_future()
        if what == "synthesizing":
            host._tts_tasks = {blocker}
        else:
            host.greeting_pending = 3200
        task = asyncio.create_task(VoiceSession._hold_wait(host, 5.0, True, time.monotonic()))
        await asyncio.sleep(0.1)
        assert not task.done()
        host._tts_tasks, host.playback.is_playing, host.greeting_pending = set(), False, 0
        assert await asyncio.wait_for(task, 1.0) is True
        blocker.cancel()

    async def test_a_backchannel_clip_does_not_hold_it_back(self) -> None:
        # "Mhm" while the fragment is held: playback, but no reply (``_assistant_audio_playing`` stays false).
        host = _HoldHost(await self._det(0.9))
        host.playback.is_playing = True
        assert await asyncio.wait_for(VoiceSession._hold_wait(host, 5.0, True, time.monotonic()), 1.0) is True

    async def test_two_speech_frames_across_two_polls_are_speech(self) -> None:
        det = await self._det(0.1)
        host = _HoldHost(det)
        host.frames = []
        task = asyncio.create_task(VoiceSession._hold_wait(host, 5.0, True, time.monotonic() - 0.05))
        for _ in range(2):  # one frame, a poll, the next frame, a poll: never both in one poll's own stretch
            seen = host.quiet_checks
            await _until(lambda seen=seen: host.quiet_checks > seen)
            host.frames.append(time.monotonic())
        seen = host.quiet_checks
        await _until(lambda: host.quiet_checks > seen)
        det._stream.p = 0.9
        assert await asyncio.wait_for(task, 6.0) is False

    async def test_a_slow_model_read_does_not_outlast_the_hold(self) -> None:
        det = await self._det(0.9)
        host = _HoldHost(det)
        stuck = asyncio.Event()

        async def read(_silence: float) -> bool:
            await stuck.wait()
            return True

        det.audio_says_done = read  # type: ignore[method-assign]
        t0 = time.monotonic()
        assert await VoiceSession._hold_wait(host, 0.3, True, t0) is False
        assert time.monotonic() - t0 < 0.3 + 0.2
        stuck.set()

    async def test_the_speculative_replys_own_synthesis_does_not_hold_it_back(self) -> None:
        host = _HoldHost(await self._det(0.9))
        blocker = asyncio.get_running_loop().create_future()
        host._tts_tasks, host._audio_hold = {blocker}, type("Hold", (), {"released": False})()
        assert await asyncio.wait_for(VoiceSession._hold_wait(host, 5.0, True, time.monotonic()), 1.0) is True
        blocker.cancel()

    def test_the_same_words_held_again_keep_their_first_anchors(self) -> None:
        host = SimpleNamespace(
            _held_user_text="I want to change my order", _hold_quiet_since=1.0, _hold_partial_since=1.5
        )
        anchors = VoiceSession._hold_release_anchors
        assert anchors(host, "I want to change my order", 5.0, 5.5) == (1.0, 1.5)  # a refinement kept them
        assert anchors(host, "I want to change my order.", 5.0, 5.5) == (1.0, 1.5)  # punctuation only
        assert anchors(host, "I want to change my order and the date", 5.0, 5.5) == (5.0, 5.5)  # merged: new words
        host._held_user_text = None
        assert anchors(host, "I want to change my order", 5.0, 5.5) == (5.0, 5.5)  # nothing held before

    async def test_not_for_a_held_text_it_was_not_granted_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        host = _HoldHost(await self._det(0.9))
        host._held_user_text = "I want to"  # replaced under the live hold (Flux eager cancel)
        await self._assert_full_hold(host, monkeypatch)

    async def test_new_words_captioned_since_the_commit_mean_no_early_release(self) -> None:
        host = _HoldHost(await self._det(0.9))
        t0 = time.monotonic()
        host._last_partial_at, host._latest_partial_text = t0 + 1e-3, "and also"
        assert await VoiceSession._hold_wait(host, 0.2, True, t0, t0) is False
        host._latest_partial_text = "I want to change"  # the held words captioned again: not new
        assert await VoiceSession._hold_wait(host, 5.0, True, t0, t0) is True

    @pytest.mark.parametrize("caption", ["my order.", "I want to change", "change my order.", "", "Order."])
    async def test_a_caption_of_the_held_words_again_does_not_stop_it(self, caption: str) -> None:
        # Their tail, a prefix, the trailing caption of a commit merged into them: nothing new was said.
        host = _HoldHost(await self._det(0.9))
        t0 = time.monotonic()
        host._last_partial_at, host._latest_partial_text = t0 + 1e-3, caption
        assert await VoiceSession._hold_wait(host, 5.0, True, t0, t0) is True

    async def test_new_words_committed_since_the_commit_mean_no_early_release(self) -> None:
        host = _HoldHost(await self._det(0.9))
        t0 = time.monotonic()
        host._caller_commit_at, host._caller_commit_text = t0 + 1e-3, "and"
        assert await VoiceSession._hold_wait(host, 0.2, True, t0, t0) is False
        host._caller_commit_text = "I want to change my order."  # the held words committed again: not new
        assert await VoiceSession._hold_wait(host, 5.0, True, t0, t0) is True

    async def test_a_reply_that_starts_during_the_read_holds_the_release(self) -> None:
        det = await self._det(0.9)
        host = _HoldHost(det)
        reads = 0

        async def done(_silence: float) -> bool:
            nonlocal reads
            reads += 1
            if reads == 1:  # a reply turn began while the first read ran, and ended soon after
                host._is_speaking = True
                asyncio.get_running_loop().call_later(0.05, setattr, host, "_is_speaking", False)
            return True

        det.audio_says_done = done
        assert await VoiceSession._hold_wait(host, 5.0, True, time.monotonic()) is True
        assert reads >= 2  # the first read's verdict was not used

    async def test_quiet_check_asks_the_vad_and_gives_up_when_it_cannot_tell(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The endpointer's own clock, moved by hand: each step at a known time, on any clock resolution (Windows
        # before Python 3.13 ticks every 15.6 ms, so "after" read right after the speech fell in its tick).
        from timbal.voice import endpointing as endpointing_module

        clock = SimpleNamespace(now=1000.0)
        fake_time = SimpleNamespace(**{name: getattr(time, name) for name in dir(time) if not name.startswith("_")})
        fake_time.monotonic = lambda: clock.now
        monkeypatch.setattr(endpointing_module, "time", fake_time)
        ep = VadEndpointer(FakeVad(), stop_silence_secs=STOP, min_speech_secs=0.064)
        rec = _Rec()
        rec.allow = False  # this test is about the VAD's memory, not commits
        ep.bind(score=rec.score, commit=rec.commit, should_commit=rec.should_commit)
        await ep.start(sample_rate=16_000)
        host = type("H", (), {"_endpointer": ep})()
        before = clock.now
        clock.now += 0.1
        ep.push(b"SSS")
        clock.now += 0.1
        ep.push(b"\x00")
        clock.now += 0.1
        after = clock.now
        assert VoiceSession._caller_quiet_since(host, before) is False
        assert VoiceSession._caller_quiet_since(host, after) is True
        clock.now += 0.1
        ep.push(b"S\x00")  # one frame: a breath or a click, not speech
        assert VoiceSession._caller_quiet_since(host, after) is True
        clock.now += 0.1
        ep.push(b"S")
        assert VoiceSession._caller_quiet_since(host, after) is False
        assert (
            VoiceSession._caller_quiet_since(host, after - ep._SPEECH_HISTORY_SECS - 1) is False
        )  # older than its memory
        host._endpointer = None
        assert VoiceSession._caller_quiet_since(host, after) is False
        await ep.close()


def test_scribe_requests_answered_with_nothing_are_not_pending() -> None:
    from timbal.voice.elevenlabs import ElevenLabsRealtimeSTT

    stt = ElevenLabsRealtimeSTT()
    assert stt.last_commit_requested_at is None
    stt._commit_requested_at = 10.0
    assert stt.last_commit_requested_at == 10.0
    stt._empty_answer_at = 10.5  # Scribe committed nothing
    assert stt.last_commit_requested_at is None
    stt._commit_requested_at = 11.0
    assert stt.last_commit_requested_at == 11.0


def test_ends_in_number() -> None:
    from timbal.voice.entity_patience import ends_in_number

    for text in (
        "My PIN is 4.",
        "The code is seven",
        "Sis, set, vuit.",
        "el codi és u",
        "Six.",
        "J O A N.",
        "Apunta el meu telèfon: sis",
        "It's 4, um.",
        "six one two, twenty",
        "vint-i-tres",
        "cuarenta y dos",
        "My PIN is 4?",  # digits said with a rising tone are still dictated
        "Account 447?",
    ):
        assert ends_in_number(text), text
    for text in (
        "Thank you.",
        "I want to change my order",
        "",
        "Perfecte, gràcies.",
        "Which one?",
        "Is it seven?",
        "The blue one.",
        "We're all set.",
        "Just once.",
        "Quiero los dos.",
        "Hi. What's the status of order 1001?",  # asked, not dictated
        "¿Dónde está el pedido 1001?",
        "Com va la comanda 1001?",
        "Is it 4?",
    ):
        assert not ends_in_number(text), text


# ---------------------------------------------------------------------------
# The real graph (only with a local copy)
# ---------------------------------------------------------------------------

_GRAPH = os.environ.get("TIMBAL_TURN_MINI_PATH")


@pytest.mark.skipif(not (_GRAPH and os.path.exists(_GRAPH)), reason="TIMBAL_TURN_MINI_PATH not set")
class TestRealGraph:
    async def test_stream_matches_a_window_scored_from_zero(self) -> None:
        from timbal.voice.turn_mini import TurnMiniModel

        model = TurnMiniModel(_GRAPH)
        await model.start(sample_rate=16_000)
        rng = np.random.default_rng(0)
        audio = (rng.standard_normal(16_000 * 3) * 0.05).astype(np.float32) * np.repeat(
            rng.uniform(0, 1, 30), 1_600
        ).astype(np.float32)
        stream = model.stream(16_000)
        for a in range(0, len(audio), 777):
            stream.push(_pcm(audio[a : a + 777]))
        await _until(lambda: stream._drain is not None and stream._drain.done() and len(stream._buf) < STEP)
        streamed = await stream.score_now()
        whole = await model.predict_complete(_pcm(audio), sample_rate=16_000)
        assert streamed == pytest.approx(whole, abs=1e-4)
        await stream.close()

    async def test_resampled_input_scores_close_to_16k(self) -> None:
        from timbal.voice.turn_mini import TurnMiniModel

        model = TurnMiniModel(_GRAPH)
        t = np.arange(48_000 * 2) / 48_000
        audio48 = (0.1 * np.sin(2 * np.pi * 220 * t) * (t < 1.2)).astype(np.float32)
        p48 = await model.predict_complete(_pcm(audio48), sample_rate=48_000)
        p16 = await model.predict_complete(_pcm(audio48[::3]), sample_rate=16_000)
        assert p48 == pytest.approx(p16, abs=0.05)
