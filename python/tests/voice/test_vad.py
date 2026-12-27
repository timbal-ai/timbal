"""Tests for the Silero VAD ONNX streaming wrapper (``timbal[voice]`` extra)."""

import asyncio
import os
from unittest.mock import AsyncMock

import pytest

np = pytest.importorskip("numpy", reason="timbal[voice] extra not installed")
pytest.importorskip("onnxruntime", reason="timbal[voice] extra not installed")

from timbal.voice.endpointing import VadEndpointer  # noqa: E402
from timbal.voice.vad import (  # noqa: E402
    _CONTEXT_SAMPLES,
    _RENEW_QUIET_FRAMES,
    _VAD_SAMPLE_RATE,
    FRAME_SAMPLES,
    SileroVad,
)


class _FakeVadOrtSession:
    """Stands in for the Silero ort session; records inputs, returns fixed probs."""

    def __init__(self, probability: float = 0.7):
        self.probability = probability
        self.calls: list[dict] = []

    def run(self, output_names, feeds):
        assert output_names is None
        assert feeds["input"].shape == (1, _CONTEXT_SAMPLES + FRAME_SAMPLES)
        assert feeds["state"].shape == (2, 1, 128)
        assert feeds["sr"].dtype == np.int64
        self.calls.append({k: v.copy() for k, v in feeds.items()})
        return [
            np.array([[self.probability]], dtype=np.float32),
            feeds["state"] + 1,  # Frame count in this particular stream.
        ]


def _vad_with_fake(
    probability: float = 0.7, sample_rate: int = _VAD_SAMPLE_RATE
) -> tuple[SileroVad, _FakeVadOrtSession]:
    vad = SileroVad()
    fake = _FakeVadOrtSession(probability)
    vad._session = fake
    vad._sample_rate = sample_rate
    return vad, fake


def _pcm(n_samples: int, value: int = 1000) -> bytes:
    return np.full(n_samples, value, dtype=np.int16).tobytes()


class TestFraming:
    def test_exact_frame_yields_one_prob(self):
        vad, fake = _vad_with_fake(0.9)
        probs = vad.process(_pcm(FRAME_SAMPLES))
        assert probs == [pytest.approx(0.9)]
        assert len(fake.calls) == 1

    def test_partial_chunks_buffer_until_full_frame(self):
        vad, fake = _vad_with_fake()
        assert vad.process(_pcm(FRAME_SAMPLES // 2)) == []
        assert len(fake.calls) == 0
        probs = vad.process(_pcm(FRAME_SAMPLES // 2))
        assert len(probs) == 1
        assert len(fake.calls) == 1

    def test_large_chunk_yields_multiple_probs(self):
        vad, fake = _vad_with_fake()
        probs = vad.process(_pcm(FRAME_SAMPLES * 3 + 10))
        assert len(probs) == 3
        assert len(fake.calls) == 3
        # The 10 leftover samples stay buffered.
        assert vad._buf.size == 10

    def test_empty_and_odd_byte_input(self):
        vad, _ = _vad_with_fake()
        assert vad.process(b"") == []
        assert vad.process(b"\x01") == []  # odd trailing byte dropped

    def test_process_before_start_raises(self):
        vad = SileroVad()
        with pytest.raises(RuntimeError):
            vad.process(_pcm(FRAME_SAMPLES))


class TestContextAndState:
    def test_first_frame_has_zero_context(self):
        vad, fake = _vad_with_fake()
        vad.process(_pcm(FRAME_SAMPLES, value=1000))
        first_input = fake.calls[0]["input"][0]
        assert not first_input[:_CONTEXT_SAMPLES].any()
        assert first_input[_CONTEXT_SAMPLES:].all()

    def test_context_carries_previous_frame_tail(self):
        vad, fake = _vad_with_fake()
        vad.process(_pcm(FRAME_SAMPLES, value=1000))
        vad.process(_pcm(FRAME_SAMPLES, value=2000))
        second_input = fake.calls[1]["input"][0]
        expected_ctx = 1000 / 32768.0
        assert second_input[:_CONTEXT_SAMPLES] == pytest.approx(expected_ctx, abs=1e-6)

    def test_recurrent_state_threads_between_calls(self):
        vad, fake = _vad_with_fake()
        vad.process(_pcm(FRAME_SAMPLES))
        vad.process(_pcm(FRAME_SAMPLES))
        # Second call must receive the state returned by the first (all ones).
        assert fake.calls[1]["state"].mean() == pytest.approx(1.0)

    def test_reset_clears_state_context_and_buffer(self):
        vad, fake = _vad_with_fake()
        vad.process(_pcm(FRAME_SAMPLES + 100))
        vad.reset()
        assert vad._buf.size == 0
        vad.process(_pcm(FRAME_SAMPLES))
        assert not fake.calls[-1]["input"][0][:_CONTEXT_SAMPLES].any()
        assert not fake.calls[-1]["state"].any()


class TestRenewal:
    """A fresh state can add speech without erasing any of the continuous detector's evidence."""

    @staticmethod
    def _fresh_frames(fake: _FakeVadOrtSession) -> list[int]:
        # Each recovery pass follows the continuous pass on the same input.
        return [
            int(fake.calls[i - 1]["state"][0, 0, 0])
            for i, call in enumerate(fake.calls)
            if i and not call["state"].any()
        ]

    def test_short_reply_is_preserved_when_only_the_continuous_state_hears_it(self):
        class WarmModel:
            def run(self, _outputs, feeds):
                state = feeds["state"]
                heard = state[0, 0, 0] >= _RENEW_QUIET_FRAMES and feeds["input"][0, -1] > 0
                return np.array([[0.9 if heard else 0.1]]), state + 1

        vad = SileroVad()
        vad._session = WarmModel()
        quiet = _pcm(_RENEW_QUIET_FRAMES * FRAME_SAMPLES, 0)
        # Losing one of eight frames drops this reply below the 250 ms interruption threshold.
        assert vad.process(quiet + _pcm(8 * FRAME_SAMPLES))[-8:] == pytest.approx([0.9] * 8)

    def test_recovery_keeps_listening_if_the_primary_is_still_deaf(self):
        class MissedWords:
            def run(self, _outputs, feeds):
                state = feeds["state"]
                heard = state[0, 0, 0] < _RENEW_QUIET_FRAMES and feeds["input"][0, -1] > 0
                return np.array([[float(heard)]]), state + 1

        vad = SileroVad()
        vad._session = MissedWords()
        vad.process(_pcm(_RENEW_QUIET_FRAMES * FRAME_SAMPLES, 0))
        for _ in range(2):
            assert vad.process(_pcm(8 * FRAME_SAMPLES) + _pcm(9 * FRAME_SAMPLES, 0)) == [1.0] * 8 + [0.0] * 9

    def test_recovery_advances_through_digital_silence(self):
        vad, fake = _vad_with_fake(0.1)
        vad.process(_pcm((_RENEW_QUIET_FRAMES + 8) * FRAME_SAMPLES, 0))
        vad.process(_pcm(FRAME_SAMPLES))
        # The next sound must see all eight silent frames in the fresh state.
        assert [int(call["state"][0, 0, 0]) for call in fake.calls[-2:]] == [_RENEW_QUIET_FRAMES + 8, 8]

    @pytest.mark.parametrize("hears_soft_word", ["fresh", "continuous"])
    @pytest.mark.parametrize("gap_frames", [1, 9])
    def test_either_state_can_hear_a_soft_followup(self, hears_soft_word: str, gap_frames: int):
        class HalfDeaf:
            def run(self, _outputs, feeds):
                # Both hear the loud word. Only one hears the softer word after the pause.
                state, level = feeds["state"], feeds["input"][0, -1]
                stream = "fresh" if state[0, 0, 0] < _RENEW_QUIET_FRAMES else "continuous"
                heard = level > 0.5 or (level > 0 and stream == hears_soft_word)
                return np.array([[float(heard)]]), state + 1

        vad = SileroVad()
        vad._session = HalfDeaf()
        vad.process(_pcm(_RENEW_QUIET_FRAMES * FRAME_SAMPLES, 0))
        assert vad.process(_pcm(8 * FRAME_SAMPLES, 20_000)) == [1.0] * 8
        assert vad.process(_pcm(gap_frames * FRAME_SAMPLES, 0)) == [0.0] * gap_frames
        assert vad.process(_pcm(8 * FRAME_SAMPLES, 5_000)) == [1.0] * 8

    def test_reset_discards_recovery(self):
        vad, fake = _vad_with_fake(0.1)
        vad.process(_pcm(FRAME_SAMPLES * (_RENEW_QUIET_FRAMES + 1)))
        vad.reset()
        fake.calls.clear()
        vad.process(_pcm(FRAME_SAMPLES))
        assert len(fake.calls) == 1
        assert not fake.calls[0]["state"].any()

    @pytest.mark.parametrize("frames_per_chunk", [1, 2, 4, 200])
    def test_state_is_renewed_after_two_quiet_seconds_and_again(self, frames_per_chunk: int):
        # Between two frames, wherever the chunk ends: the next one may be the first of the reply.
        vad, fake = _vad_with_fake(0.1)
        for _ in range(200 // frames_per_chunk):  # 6.4 s
            vad.process(_pcm(FRAME_SAMPLES * frames_per_chunk))
        assert self._fresh_frames(fake) == [63, 126, 189]

    @pytest.mark.parametrize("chunk_ms", [20, 32, 40, 64, 128])
    async def test_short_reply_at_renewal_commits_once(self, chunk_ms: int):
        class DriftingModel:
            def run(self, _outputs, feeds):
                # Lose sensitivity after 40 quiet frames until the recurrent state is reset.
                state = feeds["state"]
                frame = feeds["input"][0, -FRAME_SAMPLES:]
                heard = state[0, 0, 0] < 40 and frame.all()
                return np.array([[float(heard)]]), np.zeros_like(state) if heard else state + 1

        vad = SileroVad()
        vad._session = DriftingModel()
        commit = AsyncMock()
        ep = VadEndpointer(vad, min_delay_secs=0)
        ep.bind(score=AsyncMock(return_value=1.0), commit=commit, should_commit=lambda: True)
        await ep.start(sample_rate=_VAD_SAMPLE_RATE)

        # Speech begins at the renewal boundary, sometimes in the middle of a mic chunk.
        # All four frames are needed to clear the default 100 ms speech floor.
        pcm = _pcm(63 * FRAME_SAMPLES, 0) + _pcm(4 * FRAME_SAMPLES) + _pcm(9 * FRAME_SAMPLES, 0)
        size = chunk_ms * _VAD_SAMPLE_RATE // 1000 * 2
        for offset in range(0, len(pcm), size):
            ep.push(pcm[offset : offset + size])
        await asyncio.sleep(0)
        assert ep.speech_secs_in_window(2.0) == pytest.approx(0.128)
        commit.assert_awaited_once()
        await ep.close()

    async def test_renewal_uses_the_endpointer_speech_threshold(self):
        vad, fake = _vad_with_fake(0.4)
        ep = VadEndpointer(vad, speech_threshold=0.3)
        ep.bind(score=AsyncMock(), commit=AsyncMock(), should_commit=lambda: False)
        await ep.start(sample_rate=_VAD_SAMPLE_RATE)
        ep.push(_pcm(FRAME_SAMPLES * (_RENEW_QUIET_FRAMES + 1)))
        assert self._fresh_frames(fake) == []  # 0.4 counts as speech for this call.
        await ep.close()

    def test_state_is_never_renewed_in_speech_or_a_short_pause(self):
        vad, fake = _vad_with_fake()
        for _ in range(5):
            fake.probability = 0.5
            vad.process(_pcm(FRAME_SAMPLES * 100))
            fake.probability = 0.49
            vad.process(_pcm(FRAME_SAMPLES * (_RENEW_QUIET_FRAMES - 1)))
        assert self._fresh_frames(fake) == []
        vad.process(_pcm(FRAME_SAMPLES * 2))
        assert self._fresh_frames(fake) == [len(fake.calls) - 2]

    @pytest.mark.parametrize("sample_rate", [16_000, 8_000, 44_100, 48_000])
    def test_renewal_loses_no_audio(self, sample_rate: int):
        audio = np.random.default_rng(0).integers(-20_000, 20_000, sample_rate * 5, dtype=np.int16)

        def frames_seen(probability: float) -> tuple[np.ndarray, list[int]]:
            vad, fake = _vad_with_fake(probability, sample_rate)
            step = sample_rate // 50 + 7  # about 20 ms, never a whole number of frames
            for i in range(0, audio.size, step):
                vad.process(audio[i : i + step].tobytes())
            # A second score must use exactly the same input as the first, including its 64 samples of context.
            primary = []
            for call in fake.calls:
                if call["state"][0, 0, 0] == len(primary):
                    primary.append(call["input"])
                else:
                    np.testing.assert_array_equal(call["input"], primary[-1])
            return np.stack(primary), self._fresh_frames(fake)

        speech, never = frames_seen(0.9)
        quiet, renewed = frames_seen(0.1)
        assert never == []
        assert renewed == [63, 126]
        assert np.array_equal(quiet, speech)


class TestResampling:
    def test_48k_stride_down_to_16k(self):
        vad, fake = _vad_with_fake(sample_rate=48_000)
        # 3x the frame at 48k → exactly one 512-sample frame at 16k.
        probs = vad.process(_pcm(FRAME_SAMPLES * 3))
        assert len(probs) == 1
        assert len(fake.calls) == 1

    def test_44100_no_drift_over_many_chunks(self):
        vad, _ = _vad_with_fake(sample_rate=44_100)
        chunk = _pcm(4410)  # 100ms at 44.1k → 1600 samples at 16k
        total_probs = 0
        for _ in range(20):
            total_probs += len(vad.process(chunk))
        # 2 seconds of audio → 32000 samples at 16k → 62 full frames (+256 buffered).
        produced = total_probs * FRAME_SAMPLES + vad._buf.size
        assert produced == 32_000

    def test_16k_passthrough_no_counters(self):
        vad, _ = _vad_with_fake()
        vad.process(_pcm(FRAME_SAMPLES))
        assert vad._in_total == 0 and vad._out_total == 0


@pytest.mark.skipif(
    not os.environ.get("TIMBAL_SMART_TURN_INTEGRATION"),
    reason="set TIMBAL_SMART_TURN_INTEGRATION=1 to download and run the real checkpoint",
)
class TestRealSileroCheckpoint:
    async def test_silence_scores_low(self):
        vad = SileroVad()
        await vad.start(sample_rate=_VAD_SAMPLE_RATE)
        probs = vad.process(b"\x00\x00" * (FRAME_SAMPLES * 10))
        assert len(probs) == 10
        assert max(probs) < 0.3
