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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import structlog

from .listening import StreamStart

try:
    import av
    import numpy as np
except ImportError as e:  # pragma: no cover — exercised only without the extra
    raise ImportError(
        "Call recording requires the timbal[voice] extra (av + numpy): uv pip install 'timbal[voice]'"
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


class LiveSides:
    """The live audio of two people, written side by side as they spoke.

    A stream of a call's audio has no holes: what the network loses is filled with silence before it gets here. It can
    only come late, when this process was held up, and then all of it does. So a stream is written one chunk after the
    other, and each side waits for the other's audio of the same moment. Where a stream starts is the one thing that
    is not in the audio, and whoever starts it says so (:meth:`begin`).
    """

    #: How long one side's audio waits for the other's. Past it there is no stream there.
    HOLD_SECS = 10.0

    def __init__(
        self,
        sample_rate: int,
        write: Callable[[bytes, bytes], None],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._write = write
        self._clock = clock
        self._sample_rate = sample_rate
        self._hold = int(sample_rate * self.HOLD_SECS) * 2
        self._began = clock()
        self._waiting = (bytearray(), bytearray())
        # Where on the call each side's audio ends, in bytes.
        self._ends = [0, 0]

    @property
    def waiting_bytes(self) -> int:
        """Audio not written yet."""
        return sum(map(len, self._waiting))

    def begin(self, side: int, marker: bytes = b"") -> None:
        """Pad up to the stream's start. A plain empty chunk still means it starts now."""
        now = self._clock()
        started_at = min(now, marker.started_at) if isinstance(marker, StreamStart) else now
        self._pad(side, int((started_at - self._began) * self._sample_rate) * 2)

    def add(self, side: int, chunk: bytes) -> None:
        """``chunk``: whole samples."""
        self._waiting[side].extend(chunk)
        self._ends[side] += len(chunk)
        self._pad(1 - side, self._ends[side] - self._hold)
        self._write_both()

    def finish(self) -> None:
        """No more audio. What is left is written, over silence where the other side has none."""
        for side in (0, 1):
            self._pad(side, max(self._ends))
        self._write_both()

    def _pad(self, side: int, until: int) -> None:
        missing = until - self._ends[side]
        if missing > 0:
            self._waiting[side].extend(b"\x00" * missing)
            self._ends[side] = until

    def _write_both(self) -> None:
        size = min(map(len, self._waiting))
        if size:
            caller, person = (bytes(side[:size]) for side in self._waiting)
            for side in self._waiting:
                del side[:size]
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
        self._mic_through: float | None = None
        self._mic_before_person = 0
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
    def saved(self) -> bool:
        """Closed with its files written: ``on_saved`` has them, or is about to."""
        return self._result is not None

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
        """Caller audio: advances the call clock and drains the agent queue.

        Next to a person (:meth:`start_person`), an empty chunk marks a new stream. A ``StreamStart`` gives its time.
        """
        if self._closed or self._failed:
            return
        if not chunk:
            if self._live is not None:
                # The old caller stream ended. Its unread time cannot belong to a new one.
                self._mic_before_person = 0
                self._live.begin(0, chunk)
            return
        data = self._mic_rem + chunk
        usable = len(data) - (len(data) % 2)
        self._mic_rem = data[usable:]
        data = data[:usable]
        if not data:
            return
        self._mic_bytes += len(data)
        if self._live is not None:
            if self._mic_before_person:
                size = min(len(data), self._mic_before_person)
                self._mic_before_person -= size
                self._write(data[:size], bytes(size))
                data = data[size:]
                if not data:
                    return
            self._live.add(0, data)
            return
        self._mic_through = time.monotonic()
        agent = bytes(self._agent_pending[: len(data)])
        del self._agent_pending[: len(agent)]
        if len(agent) < len(data):
            agent += b"\x00" * (len(data) - len(agent))
        self._write(data, agent)

    def add_agent(self, chunk: bytes) -> None:
        """Agent TTS PCM: queued, drained in real time by the mic clock.

        After :meth:`start_person`, the person's audio. Empty chunks mark new streams as in :meth:`add_mic`.
        """
        if self._closed or self._failed:
            return
        if not chunk:
            if self._live is not None:
                self._live.begin(1, chunk)
            return
        self._agent_bytes += len(chunk)
        if self._live is not None:
            chunk = self._person_rem + chunk
            usable = len(chunk) - (len(chunk) % 2)
            self._person_rem = chunk[usable:]
            self._live.add(1, chunk[:usable])
            return
        self._agent_pending.extend(chunk)

    def start_person(self, *, mic_blocked: bool = False) -> None:
        """A person takes the agent's side of the recording: ``add_agent`` is now their voice, live.

        What the agent still had queued was not heard and is dropped.
        """
        self._agent_pending.clear()
        if mic_blocked and self._mic_through is not None:
            # The continuous mic still owes the PCM between the blocked frame and now. Write it
            # ahead of the live pair as it arrives, without allocating silence for the whole stall.
            elapsed = time.monotonic() - self._mic_through
            self._mic_before_person = max(0, round(elapsed * self._sample_rate)) * 2
        self._live = LiveSides(self._sample_rate, self._write, clock=time.monotonic)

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

    def discard(self) -> None:
        """Stop, and delete what was recorded. Again does nothing, or retries a file that could not be deleted.

        ``OSError`` when a file cannot be deleted; nothing more is recorded either way. ``RuntimeError`` once the
        recording has been saved: whoever ``on_saved`` gave it to has it.
        """
        if self.saved:
            raise RuntimeError("The recording has already been saved.")
        if not self._closed:
            self._closed = True
            self._agent_pending.clear()
            self._live = None
            try:
                self._container.close()
            except Exception as e:  # noqa: BLE001 - the file goes anyway
                logger.warning("recording_container_close_failed", error=str(e))
        manifest = self._path.with_suffix(".json")
        for path in (self._path, manifest, manifest.with_name(manifest.name + ".tmp")):
            path.unlink(missing_ok=True)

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
                planes = np.stack([mic_arr.astype(np.int16), agent_arr.astype(np.int16)])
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


def refuse(session: Any) -> bool:
    """``refuse_recording()`` of a :class:`~timbal.voice.VoiceSession` or a ``LiveSession``."""
    recorder = session._recorder
    if recorder is not None and recorder.saved:
        raise RuntimeError("The recording of this call has already been saved.")
    # First: whatever happens below, nothing more is recorded, saved or logged.
    session.recording_refused = True
    if recorder is not None:
        try:
            recorder.discard()
        except OSError as e:
            logger.error("recording_refused_not_deleted", path=str(recorder.audio_path), error=str(e))
            raise RuntimeError(f"The recording stopped, but its file could not be deleted: {e}") from e
    logger.info("recording_refused", session_id=session.session_id, recorded=recorder is not None)
    return True


def discard_refused(recorder: CallRecorder) -> None:
    """The call of a refused recording is over: delete what could not be deleted then. Never raises."""
    try:
        recorder.discard()
    except Exception as e:  # noqa: BLE001 - the session is closing
        logger.error("recording_refused_not_deleted", path=str(recorder.audio_path), error=str(e))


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
