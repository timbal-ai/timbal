"""Call recording: one playable audio file per voice session, plus a manifest.

The recorder reconstructs the *call as heard*, not the TTS as synthesized.
Mic PCM is the master clock — it arrives continuously in real time on both
transports — and every mic chunk drains an equal span of the agent's queued
TTS onto the same timeline (silence when the agent wasn't talking). TTS
synthesizes faster than real time, so the agent side is a queue; a barge-in
drops its unheard tail (:meth:`CallRecorder.drop_agent_tail`) exactly like
interruption truncation drops unheard text.

Layouts:

* ``"mixed"`` (default) — mono, both voices summed with a clipping guard.
  Sounds like the call did; what a human reviewing the conversation wants.
* ``"split"`` — stereo, caller left / agent right. The call-center
  convention for re-transcription/diarization where voice bleed matters.

Output is MP3 (universal ``<audio>`` playback, and frames are self-contained
so a crashed process still leaves a playable file up to the crash point),
encoded progressively via av/libmp3lame — no extra dependency beyond the
``timbal[voice]`` extra.

The recorder is deliberately fail-safe: any encoding error disables it and
logs; it never raises into the audio path of a live call.
"""

from __future__ import annotations

import fractions
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import structlog

try:
    import av
    import numpy as np
except ImportError as e:  # pragma: no cover — exercised only without the extra
    raise ImportError(
        "Call recording requires the timbal[voice] extra (av + numpy): "
        "uv pip install 'timbal[voice]'"
    ) from e

logger = structlog.get_logger("timbal.voice.recording")

# libmp3lame's fixed frame size; used until the codec context reports one.
_MP3_FRAME_SAMPLES = 1152


@dataclass
class RecordingResult:
    """What :meth:`CallRecorder.close` hands to the ``on_saved`` hook."""

    audio_path: Path
    manifest_path: Path | None
    duration_secs: float


@dataclass
class _Side:
    """One person's audio on the call's timeline. Positions are bytes from its start."""

    #: Audio in its place, not written yet. It ends at ``end``; what comes next is not decided.
    placed: bytearray = field(default_factory=bytearray)
    end: int = 0
    #: What came since and is still in doubt, in stretches without a break, and where each began if it was not late.
    held: list[bytearray] = field(default_factory=list)
    began: list[int] = field(default_factory=list)
    held_bytes: int = 0
    heard_at: int = 0
    #: How late it was running before what came was in doubt: small losses nobody waited for. Late audio only makes
    #: up for the rest.
    behind: int = 0
    #: Nothing came for so long that it is given up on, for now.
    gone: bool = False
    #: The least that was missing, and when: since then it has not caught up any further.
    least_missing: int = 0
    steady_from: int = 0
    catching_up: bool = False


class LiveSides:
    """The live audio of two people, written side by side as they spoke.

    Each side is put on the time of the call by itself, whatever the other one does. After a break, what comes is
    either late, in a burst that makes up for it, or live, because the rest was never sent (the line dropped, the
    person was gone). Which one is known only afterwards. Until then it is held, and with it what the other side said
    meanwhile: a recording can wait. Nothing is dropped either way.
    """

    #: Audio that comes later than this after what came before it is in doubt. Less is the network's unevenness.
    LAG_SECS = 0.4
    #: Coming for this long without a break and without catching up: it is live, and what is missing was never sent.
    STEADY_SECS = 1.0
    #: How long a side that sends nothing holds up the other.
    GONE_SECS = 10.0
    #: The most that is held of a side that never stops catching up.
    MOST_HELD_SECS = 60.0

    def __init__(
        self,
        sample_rate: int,
        write: Callable[[bytes, bytes], None],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._write = write
        self._clock = clock
        self._bytes_per_sec = sample_rate * 2
        self._lag, self._steady, self._gone, self._most_held = (
            int(secs * self._bytes_per_sec)
            for secs in (self.LAG_SECS, self.STEADY_SECS, self.GONE_SECS, self.MOST_HELD_SECS)
        )
        self._began = clock()
        # Nobody has said anything later than now. Audio that says otherwise (it comes faster than real time, or
        # was given up on and came after all) moves now, for both sides.
        self._ahead = 0
        self._sides = (_Side(), _Side())

    @property
    def waiting_bytes(self) -> int:
        """Audio of either side not written yet."""
        return sum(len(side.placed) + side.held_bytes for side in self._sides)

    def add(self, side: int, chunk: bytes) -> None:
        """``side``: 0 for the caller, 1 for the person. ``chunk``: whole samples, as they come."""
        now = self._now()
        it = self._sides[side]
        if it.held or it.gone or now - it.end - len(chunk) > self._lag:
            self._hold(it, chunk, now)
        else:
            self._place(it, chunk)
            it.behind = max(0, now - it.end)
        it.heard_at = max(now, it.end)
        self._give_up_on(self._sides[1 - side], now)
        self._write_placed()

    def finish(self) -> None:
        """No more audio. What is held is written, over silence where the other side has none."""
        for side in self._sides:
            self._place_undecided(side)
        end = max(side.end for side in self._sides)
        for side in self._sides:
            self._pad(side, end)
        self._write_placed()

    def _now(self) -> int:
        """Where on the timeline this moment is."""
        now = int((self._clock() - self._began) * self._bytes_per_sec) + self._ahead
        return now - now % 2

    def _place(self, it: _Side, audio: bytes | bytearray) -> None:
        it.placed.extend(audio)
        it.end += len(audio)
        self._ahead += max(0, it.end - self._now())

    def _pad(self, it: _Side, until: int) -> None:
        if until > it.end:
            it.placed.extend(b"\x00" * (until - it.end))
            it.end = until

    def _hold(self, it: _Side, chunk: bytes, now: int) -> None:
        """Keep ``chunk`` until it is known whether it is late or was said just now."""
        before = it.began[-1] + len(it.held[-1]) if it.held else it.end
        fresh = not it.held or now - len(chunk) - before > self._lag
        if fresh and it.catching_up:
            # What came before this break was late: it was making up for what is missing. What comes now is a
            # question of its own.
            self._place_held(it, late=True)
            before = it.end
        if fresh:
            it.held.append(bytearray())
            it.began.append(max(before, now - len(chunk)))
        it.held[-1].extend(chunk)
        it.held_bytes += len(chunk)
        # It was all said by now: a burst ends here, whatever part of it was late.
        floor = it.began[-2] + len(it.held[-2]) if len(it.held) > 1 else it.end
        it.began[-1] = max(floor, min(it.began[-1], now - len(it.held[-1])))
        missing = now - it.end - it.held_bytes
        if missing <= min(it.behind, self._lag) + self._lag // 4:
            self._place_held(it, late=True)
            return
        if fresh or missing < it.least_missing - self._lag // 8:
            # A break, or it is catching up: more may be on its way.
            it.least_missing, it.steady_from, it.catching_up = missing, now - len(chunk), not fresh
        elif now - it.steady_from >= self._steady:
            self._place_held(it, late=False)
        if it.held_bytes >= self._most_held:
            self._place_undecided(it)

    def _place_undecided(self, it: _Side) -> None:
        """There is no waiting to see. Audio that was making up for what is missing is late."""
        self._place_held(it, late=it.catching_up)

    def _place_held(self, it: _Side, *, late: bool) -> None:
        """``late``: it all goes on from what came before. If not, each stretch goes where it came."""
        held = list(zip(it.began, it.held, strict=True))
        it.held, it.began, it.held_bytes, it.gone, it.catching_up = [], [], 0, False, False
        if not late:
            it.behind = 0
        for began, audio in held:
            if not late:
                self._pad(it, began)
            self._place(it, audio)

    def _give_up_on(self, it: _Side, now: int) -> None:
        """A side that has sent nothing for long is silent up to now, or nearly: it may be about to speak."""
        if now - it.heard_at < self._gone:
            return
        self._place_undecided(it)
        self._pad(it, now - self._lag)
        it.gone = True

    def _write_placed(self) -> None:
        size = min(len(side.placed) for side in self._sides)
        if size:
            caller, person = (bytes(side.placed[:size]) for side in self._sides)
            for side in self._sides:
                del side.placed[:size]
            self._write(caller, person)


class CallRecorder:
    """Streaming MP3 recorder for one voice session.

    Not thread-safe; call from the session's event loop only (the session
    already does). All feed methods are no-ops after :meth:`close` or after
    an internal encoder failure.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        sample_rate: int = 16_000,
        layout: Literal["mixed", "split"] = "mixed",
        bitrate_kbps: int = 32,
        on_saved: Any = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if layout not in ("mixed", "split"):
            raise ValueError(f"layout must be 'mixed' or 'split', got {layout!r}")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._sample_rate = sample_rate
        self._layout = layout
        self._bitrate_kbps = bitrate_kbps
        #: Optional async callable awaited by the session after files are written.
        self.on_saved = on_saved
        #: Extra manifest ``meta`` entries (e.g. platform identity: org_id,
        #: project_id, ...) merged under the session's own recording_meta.
        self.meta = meta

        self._channel_layout = "mono" if layout == "mixed" else "stereo"
        self._open_container()

        # Sample alignment: chunks may split an s16 sample across calls.
        self._mic_rem = b""
        self._agent_pending = bytearray()
        self._mic_bytes = 0
        self._agent_bytes = 0
        self._samples_written = 0
        # The caller and the person who took the agent's side (``start_person``).
        self._live: LiveSides | None = None
        self._person_rem = b""
        self._closed = False
        self._failed = False
        self._result: RecordingResult | None = None

    # -- Introspection --------------------------------------------------------

    @property
    def audio_path(self) -> Path:
        return self._path

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def layout(self) -> str:
        return self._layout

    @property
    def bitrate_kbps(self) -> int:
        return self._bitrate_kbps

    @property
    def agent_pending_bytes(self) -> int:
        """Agent PCM queued but not yet drained onto the timeline. With a person on that side, either side's."""
        return len(self._agent_pending) if self._live is None else self._live.waiting_bytes

    @property
    def duration_secs(self) -> float:
        return self._samples_written / self._sample_rate

    def retarget(self, path: str | Path) -> None:
        """Reopen the encoder at ``path``. Only valid before any samples are written.

        ``build_voice_session`` mints a uuid7 and opens the MP3 under that
        name *before* a host ``on_session_built`` hook can pin
        ``session.session_id``. Call this (or assign ``session.session_id``,
        which does it) so the file stem, the manifest, and the upload path
        share the pinned id.
        """
        if self._closed or self._failed:
            raise RuntimeError("cannot retarget a closed or failed recorder")
        if self._samples_written or self._mic_bytes or self._agent_bytes or self._agent_pending or self._mic_rem:
            raise RuntimeError("cannot retarget after audio has been written")
        new_path = Path(path)
        if new_path == self._path:
            return
        new_path.parent.mkdir(parents=True, exist_ok=True)
        # Open the new encoder *before* letting go of the old one, so a failed
        # open leaves the recorder exactly as it was (still writable, still at
        # the old path) rather than pointing at a file that was never created
        # while encoding into a closed container.
        old = (self._path, self._container, self._stream, self._fifo)
        self._path = new_path
        try:
            self._open_container()
        except Exception:
            self._path, self._container, self._stream, self._fifo = old
            new_path.unlink(missing_ok=True)
            raise
        # From here the swap has happened and must be reported as such: the
        # caller sets its id only if we return. Closing / unlinking the old
        # (empty) file is cleanup, never a reason to leave the identity split.
        try:
            old[1].close()
        except Exception as e:
            logger.warning("recording_retarget_close_failed", error=str(e))
        try:
            old[0].unlink(missing_ok=True)
        except OSError as e:
            logger.warning("recording_retarget_unlink_failed", path=str(old[0]), error=str(e))

    # -- Feed points -----------------------------------------------------------

    def add_mic(self, chunk: bytes) -> None:
        """Caller audio: advances the call clock and drains the agent queue."""
        if self._closed or self._failed or not chunk:
            return
        data = self._mic_rem + chunk
        usable = len(data) - (len(data) % 2)
        self._mic_rem = data[usable:]
        data = data[:usable]
        if not data:
            return
        self._mic_bytes += len(data)
        if self._live is not None:
            self._live.add(0, data)
            return
        agent = bytes(self._agent_pending[: len(data)])
        del self._agent_pending[: len(agent)]
        if len(agent) < len(data):
            agent += b"\x00" * (len(data) - len(agent))
        self._write(data, agent)

    def add_agent(self, chunk: bytes) -> None:
        """Agent TTS PCM: queued, drained in real time by the mic clock."""
        if self._closed or self._failed or not chunk:
            return
        self._agent_bytes += len(chunk)
        if self._live is not None:
            chunk = self._person_rem + chunk
            usable = len(chunk) - (len(chunk) % 2)
            self._person_rem = chunk[usable:]
            self._live.add(1, chunk[:usable])
            return
        self._agent_pending.extend(chunk)

    def start_person(self) -> None:
        """A person takes the agent's side of the recording: ``add_agent`` is now their voice, live.

        What the agent still had queued was not heard and is dropped.
        """
        self._agent_pending.clear()
        self._live = LiveSides(self._sample_rate, self._write)

    def drop_agent_tail(self, nbytes: int) -> int:
        """Barge-in: drop the last ``nbytes`` of queued agent audio (unheard).

        Returns how many bytes were actually dropped (clamped to the queue,
        kept sample-aligned). The already-drained portion of the timeline is
        untouched — it was heard.
        """
        if self._closed or self._failed or nbytes <= 0:
            return 0
        if self._live is not None:
            # The agent's unheard audio went with ``start_person``. What is queued now is a person speaking.
            return 0
        drop = min(nbytes, len(self._agent_pending))
        drop -= drop % 2
        if drop:
            del self._agent_pending[len(self._agent_pending) - drop :]
        return drop

    # -- Finalization ----------------------------------------------------------

    def close(self, manifest: dict[str, Any] | None = None) -> RecordingResult | None:
        """Drain, flush, write the manifest. Idempotent; returns None on failure.

        Remaining queued agent audio is drained past the mic timeline — the
        call ended while it was still playing, and for uninterrupted turns it
        would have been heard.
        """
        if self._closed:
            return self._result
        self._closed = True
        if not self._failed:
            try:
                if self._live is not None:
                    self._live.finish()
                if self._agent_pending:
                    tail = bytes(self._agent_pending)
                    self._agent_pending.clear()
                    self._write(b"\x00" * len(tail), tail)
                # PyAV/libmp3lame on Windows unlinks the output when the
                # container closes with zero packets. Pad one silence frame
                # so empty sessions still leave a playable artifact next to
                # the manifest (sweepers key on both files existing).
                if self._samples_written == 0:
                    n = (self._stream.codec_context.frame_size or _MP3_FRAME_SAMPLES) * 2
                    silence = b"\x00" * n
                    self._write(silence, silence)
                self._flush()
            except Exception as e:
                self._failed = True
                logger.error("recording_finalize_failed", error=str(e), exc_info=True)
        try:
            self._container.close()
        except Exception as e:
            self._failed = True
            logger.error("recording_container_close_failed", error=str(e))

        manifest_path: Path | None = None
        if manifest is not None and not self._failed:
            # The manifest is built before the queued tail is drained above —
            # refresh the duration so it matches the file.
            if isinstance(manifest.get("audio"), dict):
                manifest["audio"]["duration_secs"] = round(self.duration_secs, 3)
            manifest_path = self._path.with_suffix(".json")
            try:
                # Atomic (tmp + rename): sweepers treat "manifest exists" as
                # "recording complete", so a half-written json must never be
                # observable.
                tmp_path = manifest_path.with_name(manifest_path.name + ".tmp")
                tmp_path.write_text(json.dumps(manifest, indent=2, default=str))
                tmp_path.replace(manifest_path)
            except Exception as e:
                manifest_path = None
                logger.error("recording_manifest_failed", error=str(e))

        if self._failed:
            return None
        self._result = RecordingResult(
            audio_path=self._path,
            manifest_path=manifest_path,
            duration_secs=self.duration_secs,
        )
        logger.info(
            "recording_saved",
            path=str(self._path),
            duration_secs=round(self._result.duration_secs, 2),
            layout=self._layout,
        )
        return self._result

    # -- Internal ---------------------------------------------------------------

    def _open_container(self) -> None:
        self._container = av.open(str(self._path), mode="w")
        self._stream = self._container.add_stream("libmp3lame", rate=self._sample_rate)
        self._stream.codec_context.layout = self._channel_layout
        self._stream.codec_context.format = "s16p"
        self._stream.codec_context.bit_rate = self._bitrate_kbps * 1000
        self._fifo = av.AudioFifo()

    def _write(self, mic: bytes, agent: bytes) -> None:
        """Encode one span (equal-length mic/agent PCM16 mono) onto the timeline."""
        try:
            mic_arr = np.frombuffer(mic, dtype=np.int16).astype(np.int32)
            agent_arr = np.frombuffer(agent, dtype=np.int16).astype(np.int32)
            if self._layout == "mixed":
                planes = np.clip(mic_arr + agent_arr, -32768, 32767).astype(np.int16)[np.newaxis, :]
            else:
                planes = np.stack(
                    [mic_arr.astype(np.int16), agent_arr.astype(np.int16)]
                )
            frame = av.AudioFrame.from_ndarray(planes, format="s16p", layout=self._channel_layout)
            frame.sample_rate = self._sample_rate
            frame.time_base = fractions.Fraction(1, self._sample_rate)
            frame.pts = self._samples_written
            self._samples_written += planes.shape[1]
            self._fifo.write(frame)
            frame_size = self._stream.codec_context.frame_size or _MP3_FRAME_SAMPLES
            while True:
                out = self._fifo.read(frame_size)
                if out is None:
                    break
                for pkt in self._stream.encode(out):
                    self._container.mux(pkt)
        except Exception as e:
            # Never raise into the live audio path — disable and log once.
            self._failed = True
            logger.error("recording_encode_failed", error=str(e), exc_info=True)

    def _flush(self) -> None:
        tail = self._fifo.read()
        if tail is not None:
            for pkt in self._stream.encode(tail):
                self._container.mux(pkt)
        for pkt in self._stream.encode(None):
            self._container.mux(pkt)


def build_manifest(
    *,
    session_id: str,
    started_at: float | None,
    meta: dict[str, Any] | None,
    transcript: list[Any],
    turns: list[Any],
    recorder: CallRecorder,
) -> dict[str, Any]:
    """Manifest JSON for the platform UI: timestamped transcript + latency chips."""
    t0 = started_at
    entries = []
    for e in transcript:
        d = e.model_dump()
        if t0 is not None:
            d["offset_ms"] = max(0, round((e.timestamp - t0) * 1000))
        entries.append(d)
    return {
        "session_id": session_id,
        "started_at": t0,
        "ended_at": time.time(),
        "meta": {**(recorder.meta or {}), **(meta or {})},
        "transcript": entries,
        "turns": [m.model_dump() for m in turns],
        "audio": {
            "file": recorder.audio_path.name,
            "format": "mp3",
            "layout": recorder.layout,
            "sample_rate": recorder.sample_rate,
            "bitrate_kbps": recorder.bitrate_kbps,
            "duration_secs": round(recorder.duration_secs, 3),
        },
    }
