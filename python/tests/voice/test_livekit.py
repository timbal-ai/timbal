"""LiveKit paced source: played-axis accounting without the FFI.

``LkPacedSource`` accepts an injected source + frame factory so these tests
run without ``timbal[voice-livekit]``. The risk is the same as WebRTC: the
pacing math drives barge-in ``heard_text``.
"""

from __future__ import annotations

import asyncio
import time
from array import array
from types import SimpleNamespace

from timbal.voice.livekit import LkPacedPlaybackTracker, LkPacedSource, audio_stream_to_pcm

_SR = 16_000
_FRAME_BYTES = int(_SR * 0.02) * 2  # 640
_LEAD_SECS = 0.04


class FakeSource:
    def __init__(self) -> None:
        self.captured: list[bytes] = []
        self.clears = 0
        self.gate: asyncio.Event | None = None
        self.entered = asyncio.Event()

    async def capture_frame(self, frame: object) -> None:
        self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        data = getattr(frame, "data", frame)
        self.captured.append(bytes(data) if not isinstance(data, bytes) else data)

    def clear_queue(self) -> None:
        self.clears += 1


def _source(**kwargs: object) -> tuple[LkPacedSource, FakeSource]:
    fake = FakeSource()
    src = LkPacedSource(
        _SR,
        source=fake,
        frame_factory=lambda pcm: SimpleNamespace(data=pcm),
        **kwargs,
    )
    return src, fake


class TestLkPacedSourceClock:
    def test_played_bytes_zero_before_any_real_audio(self) -> None:
        src, _ = _source()
        assert src.played_bytes == 0
        assert src.buffered_bytes == 0

    def test_clock_subtracts_lead_and_caps_at_emitted(self) -> None:
        t = [0.0]
        src, _ = _source(clock=lambda: t[0])
        src._started_at = 0.0
        src._emitted_bytes = 3 * _FRAME_BYTES
        t[0] = _LEAD_SECS
        assert src.played_bytes == 0
        t[0] = _LEAD_SECS + 0.02
        assert src.played_bytes == _FRAME_BYTES
        t[0] = _LEAD_SECS + 10.0
        assert src.played_bytes == 3 * _FRAME_BYTES  # cap at emitted

    def test_underrun_freezes_and_reanchors_the_clock(self) -> None:
        """After a pause the next burst must get its own lead subtraction —
        without the re-anchor, wall clock keeps running through the pause and
        newly queued frames count as played instantly."""
        t = [0.0]
        src, _ = _source(clock=lambda: t[0])
        src._started_at = 0.0
        src._emitted_bytes = 2 * _FRAME_BYTES
        # Mid-drain: emitted audio still playing out — no freeze yet.
        t[0] = _LEAD_SECS + 0.02
        src._freeze_if_drained()
        assert src._started_at == 0.0
        # Clock caught everything emitted: freeze and drop the anchor.
        t[0] = _LEAD_SECS + 0.04
        src._freeze_if_drained()
        assert src._started_at is None
        assert src.played_bytes == 2 * _FRAME_BYTES
        # Long pause: frozen, not running ahead.
        t[0] = 100.0
        assert src.played_bytes == 2 * _FRAME_BYTES
        # New burst re-anchors: nothing counts as played inside the new lead window.
        src._started_at = t[0]
        src._emitted_bytes += 3 * _FRAME_BYTES
        assert src.played_bytes == 2 * _FRAME_BYTES
        t[0] = 100.0 + _LEAD_SECS + 0.02
        assert src.played_bytes == 3 * _FRAME_BYTES

    def test_flush_freezes_played_axis_and_clears_libwebrtc(self) -> None:
        t = [0.0]
        src, fake = _source(clock=lambda: t[0], fade_secs=0)
        src.write(b"\x01\x02" * (_FRAME_BYTES // 2) * 4)
        src._started_at = 0.0
        src._emitted_bytes = _FRAME_BYTES
        t[0] = _LEAD_SECS + 0.02
        assert src.played_bytes == _FRAME_BYTES
        dropped = src.flush()
        assert dropped == 4 * _FRAME_BYTES
        assert src.buffered_bytes == 0
        assert fake.clears == 1
        assert src.played_bytes == _FRAME_BYTES
        t[0] = 100.0
        assert src.played_bytes == _FRAME_BYTES  # frozen until the next burst

    def test_flush_with_fade_keeps_libwebrtc_and_freezes_played_axis(self) -> None:
        t = [0.0]
        src, fake = _source(clock=lambda: t[0])
        src.write(b"\x01\x02" * (_FRAME_BYTES // 2) * 4)
        src._started_at = 0.0
        src._emitted_bytes = _FRAME_BYTES
        t[0] = _LEAD_SECS + 0.02
        assert src.flush() == 4 * _FRAME_BYTES
        assert fake.clears == 0  # what is already captured plays on, so the fade joins it without a gap
        assert src.buffered_bytes == 0
        assert src.played_bytes == _FRAME_BYTES
        t[0] = 100.0
        assert src.played_bytes == _FRAME_BYTES


class TestLkPacedSourcePusher:
    async def test_silence_underrun_is_not_played(self) -> None:
        src, fake = _source()
        await src.start()
        await asyncio.sleep(0.05)
        await src.aclose()
        assert src.played_bytes == 0
        assert len(fake.captured) >= 1
        assert fake.captured[0] == b"\x00" * _FRAME_BYTES

    async def test_real_pcm_is_captured_and_counted(self) -> None:
        src, fake = _source()
        src.write(b"\x01\x02" * (_FRAME_BYTES // 2))  # exactly one frame
        await src.start()
        deadline = time.monotonic() + 1.0
        while src.played_bytes < _FRAME_BYTES and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        await src.aclose()
        assert src.played_bytes == _FRAME_BYTES
        assert fake.captured[0] == b"\x01\x02" * (_FRAME_BYTES // 2)

    async def test_anchor_drops_after_the_burst_plays_out(self) -> None:
        src, _ = _source()
        src.write(b"\x01\x02" * (_FRAME_BYTES // 2))  # one frame
        await src.start()
        deadline = time.monotonic() + 1.0
        # None → burst starts (anchor set) → drains (anchor dropped, frozen).
        while (
            not (src._emitted_bytes >= _FRAME_BYTES and src._started_at is None)
            and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.01)
        await src.aclose()
        assert src._started_at is None
        assert src.played_bytes == _FRAME_BYTES

    async def test_flush_trails_off_before_the_next_audio(self) -> None:
        loud = array("h", [10_000] * (_FRAME_BYTES // 2)).tobytes()
        src, fake = _source(fade_secs=0.04)  # two frames of fade
        fake.gate = asyncio.Event()
        src.write(loud * 5)
        await src.start()
        await asyncio.wait_for(fake.entered.wait(), timeout=1.0)
        src.flush()
        src.write(b"\x01\x02" * (_FRAME_BYTES // 2))  # the next reply
        fake.gate.set()
        deadline = time.monotonic() + 1.0
        while len(fake.captured) < 4 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        await src.aclose()
        first, fade1, fade2, nxt = (array("h", c) for c in fake.captured[:4])
        assert set(first) == {10_000}  # captured before the flush: plays on as it was
        assert 9_000 < fade1[0] and fade1[0] > fade1[-1] > fade2[0] > fade2[-1] >= 0
        assert bytes(nxt) == b"\x01\x02" * (_FRAME_BYTES // 2)
        assert src._emitted_bytes == _FRAME_BYTES  # only the next reply counts

    async def test_flush_during_capture_does_not_count_the_frame(self) -> None:
        src, fake = _source(fade_secs=0)
        fake.gate = asyncio.Event()
        src.write(b"\x01\x02" * (_FRAME_BYTES // 2) * 2)
        await src.start()
        await asyncio.wait_for(fake.entered.wait(), timeout=1.0)
        src.flush()
        fake.gate.set()
        await asyncio.sleep(0.05)
        await src.aclose()
        assert src.played_bytes == 0
        assert fake.clears >= 1

    async def test_flush_during_capture_with_fade_does_not_stack_a_second_lead(self) -> None:
        """A fade leaves libwebrtc's queue in place. Restarting the pacing clock there queued a
        second lead behind it, so the next reply counted as played before the caller heard it."""
        loud = array("h", [10_000] * (_FRAME_BYTES // 2)).tobytes()
        reply = b"\x05\x06" * (_FRAME_BYTES // 2)
        src, fake = _source(fade_secs=0.04)
        plays: list[tuple[float, bytes]] = []  # when libwebrtc starts playing each frame, at line rate
        frozen: list[int] = []

        async def capture_frame(frame: SimpleNamespace) -> None:
            now = time.monotonic()
            start = max(plays[-1][0] + 0.02, now) if plays else now
            plays.append((start, frame.data))
            if not frozen and sum(data == loud for _, data in plays) == 3:
                src.flush()
                frozen.append(src.played_bytes)
                src.write(reply * 20)

        fake.capture_frame = capture_frame  # type: ignore[method-assign]
        await src.start()
        await asyncio.sleep(0.1)
        src.write(loud * 10)
        ahead = 0
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            await asyncio.sleep(0.005)
            if not frozen:
                continue
            now = time.monotonic()
            heard = sum(
                int(min(max((now - start) / 0.02, 0.0), 1.0) * _FRAME_BYTES) for start, data in plays if data == reply
            )
            if heard >= 15 * _FRAME_BYTES:
                break
            ahead = max(ahead, src.played_bytes - frozen[0] - heard)
        await src.aclose()
        assert frozen
        assert ahead < _FRAME_BYTES


class TestLkPacedPlaybackTracker:
    def test_position_is_native_truth(self) -> None:
        src, _ = _source()
        tracker = LkPacedPlaybackTracker(src)
        assert tracker.ack_received is True
        assert tracker.played_bytes == 0
        tracker.on_playback_ack(9999.0)
        assert tracker.played_bytes == 0

    async def test_interruption_flushes(self) -> None:
        src, fake = _source(fade_secs=0)
        tracker = src.tracker
        src.write(b"\x01\x02" * _FRAME_BYTES * 4)
        tracker.on_interrupted()
        assert tracker.is_playing is False
        assert src.buffered_bytes == 0
        assert fake.clears == 1


class TestAudioStreamToPcm:
    async def test_yields_frame_bytes_and_skips_empty(self) -> None:
        async def _stream():
            yield SimpleNamespace(frame=SimpleNamespace(data=b""))
            yield SimpleNamespace(frame=SimpleNamespace(data=b"\x01\x02"))
            yield SimpleNamespace(frame=SimpleNamespace(data=b"\x03\x04"))

        out = [c async for c in audio_stream_to_pcm(_stream())]
        assert out == [b"\x01\x02", b"\x03\x04"]
