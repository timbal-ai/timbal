"""The room side of ``VoiceSession.listen``: who switches it on, whose audio it gets, and what ends it."""

# ruff: noqa: ARG001, F811
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from timbal.server.livekit_session import _run_livekit_session

from .test_livekit_session import _FakeRoom, _LogRecorder, _stop, driver_env  # noqa: F401

CALLER, OPERATOR = "sip_+34900000000", "transfer-SCL_1-ab"
REMOVED, ROOM_DELETED = 4, 5


class _Session:
    audio_input = SimpleNamespace(sample_rate=16_000)
    audio_output = SimpleNamespace(sample_rate=16_000)
    recording_meta: dict | None = None
    session_id = "s"
    call_control = None

    def __init__(self) -> None:
        self.closed = False
        self.listening = False
        self.heard: list[bytes] = []
        self.finished: list[str | None] = []
        self.ended = asyncio.Event()
        self.running = asyncio.Event()

    def listen(self, audio: Any) -> None:
        self.listening = True

        async def take() -> None:
            async for chunk in audio:
                self.heard.append(chunk)

        self.taking = asyncio.create_task(take())

    async def finish_listening(self, *, ended_by: str | None = None) -> None:
        self.finished.append(ended_by)
        self.ended.set()

    async def prepare(self) -> None: ...

    async def close(self) -> None:
        self.closed = True

    async def run(self, audio_in: Any):
        self.mic = audio_in
        self.running.set()
        await asyncio.Event().wait()
        yield  # pragma: no cover - never reached


def _line(identity: str) -> SimpleNamespace:
    return SimpleNamespace(identity=identity, kind="PARTICIPANT_KIND_SIP", attributes={}, disconnect_reason=None)


class _Call:
    def __init__(self, room: _FakeRoom, log: _LogRecorder, session: _Session) -> None:
        self.room, self.log, self.session = room, log, session
        self.caller, self.operator = _line(CALLER), _line(OPERATOR)
        self.attributes: list[dict[str, str]] = []

    def joins(self, who: SimpleNamespace, audio: bytes) -> None:
        self.room.handlers["track_subscribed"](SimpleNamespace(kind=1, audio=audio), None, who)

    def leaves(self, who: SimpleNamespace) -> None:
        self.room.handlers["participant_disconnected"](who)

    def disconnected(self, reason: int) -> None:
        self.room.handlers["disconnected"](reason)

    def told_to_listen(
        self, *, to: str = OPERATOR, sender: str | None = None, topic: str = "timbal.sip.control"
    ) -> None:
        frame = {"type": "timbal.sip.listen", "participant_identity": to}
        participant = None if sender is None else SimpleNamespace(identity=sender)
        self.room.handlers["data_received"](
            SimpleNamespace(data=json.dumps(frame).encode(), topic=topic, participant=participant)
        )


async def _settle() -> None:
    for _ in range(10):
        await asyncio.sleep(0.005)


@pytest.fixture
async def call(driver_env: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    room, _guard, log, app = driver_env
    app.state.single_session_guard = None
    session = _Session()
    monkeypatch.setattr("timbal.server.livekit_session.build_voice_session", lambda *_a, **_k: (session, {}))
    rtc = sys.modules["livekit"].rtc

    class _Stream:
        def __init__(self, track: Any, **_kwargs: Any) -> None:
            self.audio = track.audio

        async def __aiter__(self):
            yield SimpleNamespace(frame=SimpleNamespace(data=self.audio))

    monkeypatch.setattr(rtc, "AudioStream", _Stream, raising=False)
    monkeypatch.setattr(rtc, "DisconnectReason", SimpleNamespace(PARTICIPANT_REMOVED=REMOVED), raising=False)
    monkeypatch.setattr(rtc, "LocalAudioTrack", SimpleNamespace(create_audio_track=lambda *_a: object()), raising=False)
    monkeypatch.setattr(rtc, "TrackPublishOptions", lambda **k: k, raising=False)
    monkeypatch.setattr(rtc, "TrackSource", SimpleNamespace(SOURCE_MICROPHONE=1), raising=False)
    made = _Call(room, log, session)

    async def set_attributes(attributes: dict[str, str]) -> None:
        made.attributes.append(attributes)

    room.local_participant.set_attributes = set_attributes
    task = asyncio.create_task(_run_livekit_session(app))
    await asyncio.wait_for(room.connected.wait(), timeout=1.0)
    await asyncio.sleep(0)
    made.joins(made.caller, b"caller")
    await asyncio.wait_for(session.running.wait(), timeout=3.0)
    yield made
    await _stop(task)


async def test_it_listens_to_the_person_whose_line_had_already_joined(call: _Call) -> None:
    # Their line is in the room, and heard, from the ring on: before anyone has the call.
    call.joins(call.operator, b"operator")
    await _settle()
    assert not call.session.listening and call.session.heard == []

    call.told_to_listen()
    await _settle()
    assert call.session.heard == [b"", b"operator"], "a stream, and what is in it"
    assert call.attributes == [{"timbal.agent_mode": "listening"}]


@pytest.mark.parametrize("left", [False, True])
async def test_before_handover_only_the_current_operator_track_is_retained(call: _Call, left: bool) -> None:
    call.joins(call.operator, b"old")
    if left:
        call.leaves(call.operator)
        call.told_to_listen()
        call.joins(call.operator, b"current")
    else:
        call.joins(call.operator, b"current")
        call.told_to_listen()
    await _settle()
    assert call.session.heard == [b"", b"current"]


async def test_delayed_stream_markers_keep_both_tracks_at_their_start_times(
    call: _Call, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("av")
    from timbal.voice.recording import CallRecorder, LiveSides

    now = 10.0
    monkeypatch.setattr("timbal.server.livekit_session.time", SimpleNamespace(monotonic=lambda: now))
    recorder = CallRecorder(tmp_path / "call.mp3", layout="split")
    recorded: list[tuple[bytes, bytes]] = []
    recorder._live = LiveSides(recorder.sample_rate, lambda a, b: recorded.append((a, b)), clock=lambda: now)
    mic = call.session.mic
    assert await anext(mic) == b"caller"
    call.told_to_listen()
    now += 0.125
    call.joins(call.operator, b"\x01\x00")
    await _settle()
    now += 0.125
    call.joins(call.caller, b"\x02\x00")
    caller = [await anext(mic), await anext(mic)]

    # Simulate the consumer being held up after capture. Both markers arrive together.
    now += 0.25
    for data in call.session.heard:
        recorder.add_agent(data)
    for data in caller:
        recorder.add_mic(data)
    recorder.close()
    left, right = (b"".join(side) for side in zip(*recorded, strict=True))
    silence = bytes(recorder.sample_rate // 8 * 2)  # 125 ms of PCM16
    assert left == silence * 2 + b"\x02\x00"
    assert right == silence + b"\x01\x00" + silence


async def test_a_line_whose_audio_comes_late_or_again_is_still_theirs(call: _Call) -> None:
    call.told_to_listen()
    await _settle()
    call.joins(call.operator, b"one")
    call.joins(call.operator, b"two")
    await _settle()
    assert call.session.heard == [b"", b"one", b"", b"two"], "two streams"


@pytest.mark.parametrize(
    "packet", [{"sender": CALLER}, {"topic": "timbal.events"}, {"to": CALLER}, {"to": ""}], ids=str
)
async def test_only_the_platform_can_silence_the_agent(call: _Call, packet: dict[str, Any]) -> None:
    call.told_to_listen(**packet)
    await _settle()
    assert not call.session.listening and call.attributes == []


async def test_who_leaves_first_ended_it(call: _Call) -> None:
    call.joins(call.operator, b"operator")
    call.told_to_listen()
    await _settle()
    call.leaves(call.operator)
    # The platform then closes the room, on the caller too.
    call.leaves(call.caller)
    call.disconnected(ROOM_DELETED)
    await _settle()
    assert call.session.finished[0] == "operator"
    assert not call.session.closed, "the agent has a last turn"


@pytest.mark.parametrize("who", ["operator", "caller"])
async def test_hangup_in_the_same_tick_as_listen(call: _Call, who: str) -> None:
    call.joins(call.operator, b"operator")
    call.told_to_listen()
    call.leaves(getattr(call, who))
    await asyncio.wait_for(call.session.ended.wait(), timeout=1)
    assert call.session.finished == [who]
    assert call.attributes == []


async def test_the_caller_hanging_up_ends_it(call: _Call) -> None:
    call.told_to_listen()
    await _settle()
    call.leaves(call.caller)
    await _settle()
    assert call.session.finished == ["caller"] and not call.session.closed


async def test_a_room_closed_with_nobody_seen_leaving_still_gives_a_last_turn(call: _Call) -> None:
    call.told_to_listen()
    await _settle()
    call.disconnected(ROOM_DELETED)
    await _settle()
    assert call.session.finished == [None] and not call.session.closed


async def test_an_agent_the_platform_takes_out_just_ends(call: _Call) -> None:
    # The platform did not take the listening for an answer: the call was handed over as if nobody listened.
    call.told_to_listen()
    await _settle()
    call.disconnected(REMOVED)
    await _settle()
    assert call.session.finished == [] and call.session.closed


async def test_someone_else_leaving_ends_nothing(call: _Call) -> None:
    call.told_to_listen()
    await _settle()
    call.leaves(_line("transfer-SCL_1-earlier"))
    await _settle()
    assert call.session.finished == [] and not call.session.closed


async def test_without_listening_a_hang_up_is_what_it_was(call: _Call) -> None:
    call.leaves(call.operator)
    await _settle()
    assert not call.session.closed
    call.disconnected(ROOM_DELETED)
    await _settle()
    assert call.session.finished == [] and call.session.closed


async def test_a_session_that_cannot_listen_never_says_it_does(call: _Call, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_audio: Any) -> None:
        raise RuntimeError("already handed over")

    monkeypatch.setattr(call.session, "listen", refuse)
    call.told_to_listen()
    await _settle()
    assert call.attributes == [] and "voice_livekit_listen_failed" in call.log.events
