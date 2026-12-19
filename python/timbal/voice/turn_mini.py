"""p99lab turn-1-mini as a streaming end-of-turn model (ONNX, CPU).

turn-1-mini (https://huggingface.co/p99lab/turn-1-mini, Apache-2.0, copyright 2026 p99lab) is a 5.3M-parameter causal
audio model. It hears the caller's audio as it arrives, 160 ms at a time, and keeps its own state between steps, so
``P(end of turn)`` can be read at any moment of a pause without re-scoring a window. Smart Turn is scored once per
pause; this model is meant to be read again and again while the pause grows (see
:class:`~timbal.voice.turn_detection.StreamingAudioTurnDetector`).

In a five-fold simulation on LiveKit's eot-bench with Scribe transcripts and 100 ms polling, a streaming policy
reduced mean wait by 189 ms in English and 171 ms in Spanish compared with Smart Turn scored once. Both policies
targeted 5% cut-offs on the training folds and cut 5.0–5.1% of mid-turn pauses on held-out conversations.

The graph is one 160 ms step with fixed shapes: 2,560 samples of 16 kHz mono in, 7 state tensors in and out, 8 values
of ``P(end of turn)`` out (one per 20 ms frame, the last is "now"). The 4 kHz low-pass and the log-mel run inside the
graph. One step costs about 2.4 ms of one CPU core (M1 Pro), so a live call spends about 1.5% of a core on it.
State is 0.8 MB per call. Steps run in the default executor, one at a time per call, never on the event loop.

Requires the ``timbal[voice]`` extra (``onnxruntime`` + ``huggingface_hub``).
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
from functools import lru_cache

import numpy as np
import structlog

from .eou import AudioEouModel

logger = structlog.get_logger("timbal.voice.turn_mini")

REPO_ID = "p99lab/turn-1-mini"
FILENAME = "onnx/turn-1-mini.step.onnx"
# Pinned: the repo publishes new model versions under the same file names.
REVISION = "d548240397d5449901559eb09f87cdfcad70420e"
SHA256 = "e747b182d685c7db489a3ea2e12bdcd65bac506fcddec00ed3cd0bf9f209fd11"
PATH_ENV = "TIMBAL_TURN_MINI_PATH"
"""A local copy of ``turn-1-mini.step.onnx`` (skips the download and the checksum)."""

SAMPLE_RATE = 16_000
STEP = 2_560  # 160 ms
FRAME = 320  # 20 ms: one output value
_STATE_NAMES = ("audio", "conv1", "conv2", "k", "v", "k_valid", "h6")
_OUTPUTS = ["probs"] + [f"new_state_{name}" for name in _STATE_NAMES]
LOAD_RETRY_SECS = 60.0
"""After a failed load (no network at boot, a bad file), calls starting within this long fall back to the text at once
instead of each waiting on another download attempt."""
FIRED_TTL_SECS = 2.0
"""How long the score that ended a pause stands for the commit it sent. The commit comes back in well under a second;
a score older than this belongs to a pause whose commit was dropped or decided elsewhere."""


def _download() -> str:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, revision=REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        path = None
    if path is None or not _matches_checksum(path):
        # Not cached, or a cached copy that is corrupt or cut short: fetched (again). Left in place, a bad copy would
        # fail every later load the same way; removed first, since a cache without symlinks (Windows by default)
        # keeps the snapshot file a forced download finds there.
        if path is not None:
            os.remove(path)
        path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, revision=REVISION, force_download=path is not None)
        if not _matches_checksum(path):
            raise RuntimeError(f"{REPO_ID}/{FILENAME} at {REVISION[:12]} does not match its pinned checksum")
    return path


def _matches_checksum(path: str) -> bool:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == SHA256


@lru_cache(maxsize=4)
def _load_session(path: str):
    """One ONNX session per file, shared by every call: ``run`` is thread-safe and the state lives with the caller."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    # One thread: a step is a few ms, and more threads would compete with the other calls on the host.
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    session = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
    logger.info("turn_mini_model_loaded", path=path)
    return session


class TurnMiniModel(AudioEouModel):
    """The shared model. :meth:`stream` opens the per-call state; :meth:`predict_complete` scores a window from zero.

    ``predict_complete`` exists so the model also fits where an :class:`~timbal.voice.eou.AudioEouModel` is expected
    (it streams the window through a fresh state, about 2.4 ms per 160 ms of audio). The streaming detector does not
    use it: it reads :class:`TurnMiniStream`, which has heard the whole call.
    """

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path or os.environ.get(PATH_ENV) or None
        self._session = None
        self._lock = threading.Lock()
        self._failed_at: float | None = None
        self._load_error = ""

    async def start(self, *, sample_rate: int) -> None:  # noqa: ARG002
        if self._session is None:
            await asyncio.get_running_loop().run_in_executor(None, self._ensure_loaded)

    def _ensure_loaded(self):
        with self._lock:
            if self._session is None:
                if self._failed_at is not None and time.monotonic() - self._failed_at < LOAD_RETRY_SECS:
                    raise RuntimeError(f"turn-1-mini did not load: {self._load_error}")
                try:
                    self._session = _load_session(str(self.model_path or _download()))
                except Exception as e:
                    self._failed_at, self._load_error = time.monotonic(), str(e) or type(e).__name__
                    raise
                self._failed_at = None
            return self._session

    async def close(self) -> None:
        # Shared across calls; keep it loaded for the process.
        pass

    def zero_state(self) -> dict[str, np.ndarray]:
        session = self._ensure_loaded()
        return {i.name: np.zeros(i.shape, np.float32) for i in session.get_inputs() if i.name != "audio"}

    def step(self, audio: np.ndarray, state: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """One 160 ms step: ``(8 probabilities, new state)``. Blocking; call it off the event loop."""
        session = self._ensure_loaded()
        out = session.run(_OUTPUTS, {"audio": audio.reshape(1, STEP), **state})
        return out[0], {f"state_{name}": value for name, value in zip(_STATE_NAMES, out[1:], strict=True)}

    def stream(self, sample_rate: int) -> TurnMiniStream:
        return TurnMiniStream(self, sample_rate)

    async def predict_complete(self, pcm: bytes, *, sample_rate: int) -> float:
        await self.start(sample_rate=sample_rate)
        return await asyncio.get_running_loop().run_in_executor(None, self._score_window, pcm, sample_rate)

    def _score_window(self, pcm: bytes, sample_rate: int) -> float:
        audio = _LinearResampler(sample_rate, SAMPLE_RATE)(_pcm16_to_float(pcm))
        state, last = self.zero_state(), 0.0
        for start in range(0, len(audio), STEP):
            chunk = audio[start : start + STEP]
            frames = len(chunk) // FRAME
            if frames == 0:
                break
            padded = np.zeros(STEP, np.float32)
            padded[: len(chunk)] = chunk
            probs, state = self.step(padded, state)
            last = float(probs[frames - 1])
        return last


def _pcm16_to_float(pcm: bytes) -> np.ndarray:
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return np.multiply(np.frombuffer(pcm, dtype=np.int16), 1 / 32768, dtype=np.float32)


_ANTI_ALIAS_HZ = 7_000.0
_ANTI_ALIAS_TAPS = 63


class _LinearResampler:
    """Streaming linear resampler: consecutive chunks give the same samples as one call on the whole signal.

    Going down to 16 kHz it low-passes first (63-tap Hamming-windowed sinc at 7 kHz, about 50 dB down from 8.5 kHz):
    without it, 12-20 kHz content of a 48 kHz mic would fold into the 0-4 kHz band the model keeps.
    """

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        self.ratio = src_rate / dst_rate
        self.identity = src_rate == dst_rate
        self._carry = np.zeros(0, np.float32)  # the last input sample of the previous chunk
        self._next = 0.0  # position of the next output sample, in input samples from the buffer start
        self._taps: np.ndarray | None = None
        if src_rate > dst_rate:
            t = np.arange(_ANTI_ALIAS_TAPS) - (_ANTI_ALIAS_TAPS - 1) / 2
            taps = np.sinc(2 * min(_ANTI_ALIAS_HZ, 0.45 * dst_rate) / src_rate * t) * np.hamming(_ANTI_ALIAS_TAPS)
            self._taps = (taps / taps.sum()).astype(np.float32)
            self._history = np.zeros(_ANTI_ALIAS_TAPS - 1, np.float32)

    def _low_pass(self, x: np.ndarray) -> np.ndarray:
        if self._taps is None:
            return x
        buf = np.concatenate([self._history, x])
        self._history = buf[-(_ANTI_ALIAS_TAPS - 1) :]
        return np.convolve(buf, self._taps, mode="valid").astype(np.float32, copy=False)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.identity or not x.size:
            return x
        x = self._low_pass(x)
        if self.ratio.is_integer():
            # At 48 kHz every third filtered sample lands exactly on the 16 kHz clock.
            # Keep the phase even when a chunk ends between output samples.
            start, stride = int(self._next), int(self.ratio)
            self._next = (start - len(x)) % stride
            return x[start::stride]
        x = np.concatenate([self._carry, x])
        last = len(x) - 1
        n = int(np.floor((last - self._next) / self.ratio + 1e-9)) + 1 if last >= self._next else 0
        positions = self._next + self.ratio * np.arange(n)
        y = np.interp(positions, np.arange(len(x)), x).astype(np.float32)
        self._next = (self._next + self.ratio * n) - last
        self._carry = x[-1:]
        return y


class TurnMiniStream:
    """One call's state. :meth:`push` takes every mic chunk; :meth:`score_now` reads ``P(end of turn)`` at any time.

    Steps run in the default executor, one at a time, in order. A read between steps pads the audio that has not
    filled a step yet with zeros and runs it on a copy of the state (the model card's recipe), so the answer is at
    most 20 ms old instead of 160 ms.
    """

    def __init__(self, model: TurnMiniModel, sample_rate: int) -> None:
        self.model = model
        self._resample = _LinearResampler(int(sample_rate) or SAMPLE_RATE, SAMPLE_RATE)
        self._state: dict[str, np.ndarray] | None = None
        self._buf = np.zeros(0, np.float32)  # 16 kHz samples not stepped yet
        self._latest: float | None = None
        self._drain: asyncio.Task[None] | None = None
        self._closed = False
        self._failed = False
        self._fired: tuple[float, float] | None = None  # (score, monotonic time it was marked)
        self._odd = b""  # a chunk's trailing odd byte, the first half of the next chunk's first sample
        self._gen = 0  # bumped when the backlog is dropped: a step in flight then belongs to audio that is gone
        self._step_errors = 0  # in a row
        # Steps that fall this far behind the call start over (see push).
        self._max_buf = SAMPLE_RATE * 10

    @property
    def available(self) -> bool:
        return not self._failed and not self._closed

    MAX_STEP_ERRORS = 3
    """Step failures in a row before the stream gives up for the call (one is dropped audio, three is a broken model)."""

    def _start_over(self) -> None:
        """Drop the audio not stepped yet and the state: what follows is stepped from a fresh state."""
        self._gen += 1
        self._buf = np.zeros(0, np.float32)
        self._state = None
        self._latest = None
        self._fired = None

    def push(self, pcm: bytes) -> None:
        if not self.available or not pcm:
            return
        if self._odd:
            pcm, self._odd = self._odd + pcm, b""
        if len(pcm) % 2:
            pcm, self._odd = pcm[:-1], pcm[-1:]
        if not pcm:
            return
        samples = self._resample(_pcm16_to_float(pcm))
        self._buf = np.concatenate([self._buf, samples]) if self._buf.size else samples
        if len(self._buf) > self._max_buf:
            # Steps are seconds behind the call (a starved executor, a stalled loop): their scores would describe
            # audio long gone, and trimming the front would pair the state with the wrong samples. Drop the backlog
            # and start over from a fresh state; reads say nothing (None) until a step on new audio lands, so the
            # detector decides on the text and its timers meanwhile.
            self._start_over()
            logger.warning("turn_mini_fell_behind", buffered_secs=self._max_buf / SAMPLE_RATE)
            return
        if len(self._buf) >= STEP and (self._drain is None or self._drain.done()):
            try:
                self._drain = asyncio.get_running_loop().create_task(self._run_steps())
            except RuntimeError:  # no running loop (sync tests): steps wait for the next push on a loop
                pass

    async def _run_steps(self) -> None:
        loop = asyncio.get_running_loop()
        gen = self._gen
        try:
            while len(self._buf) >= STEP and not self._closed:
                gen = self._gen
                if self._state is None:
                    self._state = await loop.run_in_executor(None, self.model.zero_state)
                    continue
                chunk, state = self._buf[:STEP], self._state
                probs, new_state = await loop.run_in_executor(None, self.model.step, chunk, state)
                if gen != self._gen:
                    continue  # the backlog was dropped meanwhile: this step was on audio that is gone
                # Both swap together, on the loop, so a read never pairs a state with the wrong audio.
                self._state, self._buf = new_state, self._buf[STEP:]
                self._latest = float(probs[-1])
                self._step_errors = 0
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if gen != self._gen:
                return  # a step on audio already dropped: nothing of it to undo, and the model may be fine
            self._step_errors += 1
            if self._step_errors >= self.MAX_STEP_ERRORS:
                self._failed = True
            else:
                self._start_over()
            logger.warning("turn_mini_step_failed", error=str(e), errors=self._step_errors, off=self._failed)

    STALE_STEPS = 2
    """Steps of audio waiting past which the last score is too old to read (the executor is falling behind)."""

    def _behind(self) -> bool:
        return len(self._buf) > self.STALE_STEPS * STEP

    def score(self) -> float | None:
        """The last full step's ``P(end of turn)``; ``None`` before the first step, or while it is behind."""
        return None if self._failed or self._behind() else self._latest

    async def score_now(self) -> float | None:
        """``P(end of turn)`` for the audio heard so far: to the last 20 ms frame when the stream is caught up.

        While a step runs, the last full step's (up to :attr:`STALE_STEPS` steps old); ``None`` past that.
        """
        if not self.available:
            return None
        if self._behind():
            return None  # what it last read is too old to stand for the audio heard now
        busy = self._drain is not None and not self._drain.done()
        frames = min(len(self._buf) // FRAME, STEP // FRAME)
        if busy or frames == 0 or self._state is None:
            return self._latest
        padded = np.zeros(STEP, np.float32)
        padded[: frames * FRAME] = self._buf[: frames * FRAME]
        gen, state = self._gen, self._state
        try:
            probs, _ = await asyncio.get_running_loop().run_in_executor(None, self.model.step, padded, state)
        except Exception as e:
            logger.warning("turn_mini_peek_failed", error=str(e))
            return self._latest
        if not self.available:
            return None  # closed or given up meanwhile: it reads nothing, as before the peek
        if gen != self._gen:
            return self._latest  # the audio it read was dropped meanwhile
        if self._state is not state:
            # A step on the real samples landed meanwhile: it heard those frames and what came after them (a word
            # the caller resumed with), where this peek heard silence.
            return self._latest
        return float(probs[frames - 1])

    # The endpointer ends a pause on a score; the detector deciding that commit must not read a later, lower one.
    def mark_fired(self, p: float) -> None:
        self._fired = (p, time.monotonic())

    def clear_fired(self) -> None:
        self._fired = None

    def take_fired(self, *, answered_empty_at: float | None = None) -> float | None:
        """The score that ended the pause, used once; ``None`` once stale, or fired at or before
        ``answered_empty_at``, when its commit request got nothing back."""
        fired, self._fired = self._fired, None
        if fired is None or time.monotonic() - fired[1] > FIRED_TTL_SECS:
            return None
        if answered_empty_at is not None and fired[1] <= answered_empty_at:
            return None
        return fired[0]

    async def close(self) -> None:
        self._closed = True
        drain, self._drain = self._drain, None
        # A step in flight keeps its own references; the drain checks ``_closed`` before it touches these again.
        self._buf = np.zeros(0, np.float32)
        self._state = None
        if drain is not None and not drain.done():
            drain.cancel()
            try:
                await drain
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise  # our caller is being cancelled, not just the drain
            except Exception:
                pass
