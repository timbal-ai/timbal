"""End-to-end tests for the telephony routes (Twilio + Telnyx).

Mocks ElevenLabs STT/TTS at the module boundary (like ``test_voice_ws``) so
the full media-WS bridge — start-frame handshake, μ-law decode/encode,
resampling, mark bookkeeping — is exercised through a real Starlette
TestClient WebSocket speaking each provider's dialect.
"""

# ruff: noqa: ARG002
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import MagicMock, call
from urllib.parse import parse_qsl

import httpx
import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from timbal.server.http import create_app
from timbal.voice import (
    AudioInputConfig,
    AudioOutputConfig,
    SpeechToText,
    TextToSpeech,
    TranscriptEvent,
)
from timbal.voice.telephony import ulaw_decode

from .voice_env import VOICE_ENV_KEYS

# ---------------------------------------------------------------------------
# Mocks (constructor-compatible with the ElevenLabs classes)
# ---------------------------------------------------------------------------


def _make_stt_class(script: list[TranscriptEvent] | None = None):
    """STT that replays *script* on connect(), then ends the event stream."""
    _script = list(script or [])

    class _STT(SpeechToText):
        pushed: list[bytes] = []

        def __init__(self, api_key=None):
            self._queue: asyncio.Queue[TranscriptEvent | None] = asyncio.Queue()

        async def connect(self, config: AudioInputConfig) -> None:
            for ev in _script:
                await self._queue.put(ev)
            await self._queue.put(None)

        async def push_audio(self, chunk: bytes) -> None:
            type(self).pushed.append(chunk)

        async def commit(self) -> None:
            pass

        async def events(self) -> AsyncIterator[TranscriptEvent]:
            while True:
                item = await self._queue.get()
                if item is None:
                    break
                if item.text:
                    yield item

        async def close(self) -> None:
            pass

    return _STT


def _make_manual_stt_class():
    """STT whose event stream ends only when the session closes it."""

    class _STT(SpeechToText):
        pushed: list[bytes] = []

        def __init__(self, api_key=None):
            self._queue: asyncio.Queue[None] = asyncio.Queue()

        async def connect(self, config: AudioInputConfig) -> None:
            pass

        async def push_audio(self, chunk: bytes) -> None:
            type(self).pushed.append(chunk)

        async def commit(self) -> None:
            pass

        async def events(self) -> AsyncIterator[TranscriptEvent]:
            while True:
                if await self._queue.get() is None:
                    break
                yield  # pragma: no cover

        async def close(self) -> None:
            await self._queue.put(None)

    return _STT


def _make_tts_class(chunk: bytes, num_chunks: int = 2):
    class _TTS(TextToSpeech):
        def __init__(self, api_key=None):
            pass

        async def connect(self, config: AudioOutputConfig) -> None:
            pass

        async def synthesize(self, text: str) -> AsyncIterator[bytes]:
            for _ in range(num_chunks):
                yield chunk

        async def close(self) -> None:
            pass

    return _TTS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_agent_module(tmp_path: Path) -> str:
    mod = tmp_path / "phone_agent.py"
    mod.write_text(
        "from timbal import Agent\n"
        "from timbal.core.test_model import TestModel\n"
        "agent = Agent(name='phone_test', model=TestModel(responses=['Hi there!']), tools=[])\n"
    )
    return f"{mod.resolve()}::agent"


def _setup_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stt_cls, tts_cls):
    monkeypatch.setenv("TIMBAL_RUNNABLE", _write_agent_module(tmp_path))
    for k in VOICE_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TELNYX_PUBLIC_KEY", raising=False)
    monkeypatch.setattr("timbal.voice.elevenlabs.ElevenLabsRealtimeSTT", stt_cls)
    monkeypatch.setattr("timbal.voice.elevenlabs.ElevenLabsStreamTTS", tts_cls)
    return create_app()


def _host_runnable(monkeypatch: pytest.MonkeyPatch, stt_cls, tts_cls):
    """An Agent for a host that is not ``timbal.server`` (no lifespan, no
    ``TIMBAL_RUNNABLE``), with the same adapter mocks as ``_setup_app``."""
    from timbal import Agent
    from timbal.core.test_model import TestModel

    for k in VOICE_ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("timbal.voice.elevenlabs.ElevenLabsRealtimeSTT", stt_cls)
    monkeypatch.setattr("timbal.voice.elevenlabs.ElevenLabsStreamTTS", tts_cls)
    return Agent(name="phone_host", model=TestModel(responses=["Hi there!"]), tools=[])


def _collect_frames(ws) -> list[dict]:
    frames: list[dict] = []
    while True:
        try:
            frames.append(ws.receive_json())
        except Exception:
            break
    return frames


def _twilio_start_frame(custom: dict | None = None) -> dict:
    return {
        "event": "start",
        "sequenceNumber": "1",
        "streamSid": "MZ_test_stream",
        "start": {
            "accountSid": "AC_test",
            "callSid": "CA_test_call",
            "tracks": ["inbound"],
            "customParameters": {"turn_detector": "heuristic", **(custom or {})},
            "mediaFormat": {"encoding": "audio/x-mulaw", "sampleRate": 8000, "channels": 1},
        },
    }


def _telnyx_start_frame() -> dict:
    return {
        "event": "start",
        "sequence_number": "1",
        "stream_id": "tx-stream-1",
        "start": {
            "user_id": "u-1",
            "call_control_id": "v2:CC_test",
            "from": "+13120000001",
            "to": "+13120000002",
            "custom_parameters": {"turn_detector": "heuristic"},
            "media_format": {"encoding": "PCMU", "sample_rate": 8000, "channels": 1},
        },
    }


# 100ms of PCM16 @ 16kHz per TTS chunk → ~800 μ-law bytes downlink per chunk.
_TTS_CHUNK = b"\x00\x01" * 1600


# ---------------------------------------------------------------------------
# Media WS bridge
# ---------------------------------------------------------------------------


class TestTwilioBridge:
    def test_deployed_stream_preserves_direction_and_server_defaults(self, monkeypatch, tmp_path):
        pytest.importorskip("av")
        from unittest.mock import Mock

        from timbal.server import voice

        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        monkeypatch.setenv("TIMBAL_PROJECT_ENV_ID", "42")
        merge = Mock(wraps=voice.merge_client_voice_overrides)
        monkeypatch.setattr(voice, "merge_client_voice_overrides", merge)
        with TestClient(app) as client, client.websocket_connect("/voice/twilio/stream") as ws:
            ws.send_json(_twilio_start_frame({"model": "client/model", "direction": "outbound", "greeting": "hello"}))
            _collect_frames(ws)
        # Both the bridge's wire rate calculation and the session build must use the same policy.
        assert len(merge.call_args_list) >= 2
        assert all(call.args[1] == {"direction": "outbound"} for call in merge.call_args_list)

    def test_turn_produces_media_and_marks(self, monkeypatch, tmp_path) -> None:
        pytest.importorskip("av")
        stt_cls = _make_stt_class([TranscriptEvent(type="committed", text="Hello")])
        app = _setup_app(monkeypatch, tmp_path, stt_cls, _make_tts_class(_TTS_CHUNK))

        with TestClient(app) as client, client.websocket_connect("/voice/twilio/stream") as ws:
            ws.send_json({"event": "connected", "protocol": "Call", "version": "1.0.0"})
            ws.send_json(_twilio_start_frame())
            frames = _collect_frames(ws)

        # Session teardown may fire a trailing clear (audio still "playing"
        # when the session ends counts as an interruption), followed by the
        # reply's faded tail. The turn is what came before it.
        events = [f["event"] for f in frames]
        if "clear" in events:
            after = [f for f in frames[events.index("clear") :] if f["event"] == "media"]
            assert len(after) <= 1
            for f in after:
                tail = memoryview(ulaw_decode(base64.b64decode(f["media"]["payload"]))).cast("h")
                assert len(tail) <= 800  # 100ms at 8kHz
                assert all(abs(a) >= abs(b) for a, b in zip(tail, tail[1:], strict=False))
            frames = frames[: events.index("clear")]
        media = [f for f in frames if f["event"] == "media"]
        marks = [f for f in frames if f["event"] == "mark"]
        assert media, f"no media frames in {events}"
        assert all(f["streamSid"] == "MZ_test_stream" for f in media + marks)

        # Two 100ms TTS chunks → ~1600 μ-law bytes total on the wire.
        total_ulaw = sum(len(base64.b64decode(f["media"]["payload"])) for f in media)
        assert 1300 <= total_ulaw <= 1900

        # Marks ride cumulative byte counts and pair 1:1 with media frames.
        assert len(marks) == len(media)
        names = [int(f["mark"]["name"]) for f in marks]
        assert names == sorted(names)
        assert names[-1] == total_ulaw

    def test_uplink_audio_reaches_stt_resampled(self, monkeypatch, tmp_path) -> None:
        pytest.importorskip("av")
        stt_cls = _make_manual_stt_class()
        app = _setup_app(monkeypatch, tmp_path, stt_cls, _make_tts_class(_TTS_CHUNK))

        # 40ms of μ-law silence @8k → 640 PCM bytes → ~1280 bytes at 16k.
        payload = base64.b64encode(b"\xff" * 320).decode()
        with TestClient(app) as client, client.websocket_connect("/voice/twilio/stream") as ws:
            ws.send_json({"event": "connected"})
            ws.send_json(_twilio_start_frame())
            ws.send_json({
                "event": "media",
                "streamSid": "MZ_test_stream",
                "media": {"track": "inbound", "chunk": "1", "timestamp": "5", "payload": payload},
            })
            ws.send_json({"event": "stop", "streamSid": "MZ_test_stream", "stop": {}})
            _collect_frames(ws)

        pushed = b"".join(stt_cls.pushed)
        assert 1100 <= len(pushed) <= 1300
        # μ-law 0xFF decodes to digital zero — silence in, silence out.
        assert set(pushed) == {0}

    def test_keypad_digits_reach_the_session(self, monkeypatch, tmp_path) -> None:
        pytest.importorskip("av")
        from timbal.voice import VoiceSession

        pressed: list[str] = []
        monkeypatch.setattr(VoiceSession, "submit_dtmf", lambda self, digit: pressed.append(digit) or True)
        logger = MagicMock()
        monkeypatch.setattr("timbal.server.telephony.logger", logger)
        app = _setup_app(monkeypatch, tmp_path, _make_manual_stt_class(), _make_tts_class(_TTS_CHUNK))
        with TestClient(app) as client, client.websocket_connect("/voice/twilio/stream") as ws:
            ws.send_json({"event": "connected"})
            ws.send_json(_twilio_start_frame())
            for digit in "12#":
                ws.send_json({"event": "dtmf", "streamSid": "MZ_test_stream", "dtmf": {"track": "inbound_track", "digit": digit}})
            ws.send_json({"event": "stop", "streamSid": "MZ_test_stream", "stop": {}})
            _collect_frames(ws)
        assert pressed == ["1", "2", "#"]
        # That a key was pressed, never which: it can be part of a card number or a PIN.
        logged = [line for line in logger.info.mock_calls if line.args[0] == "telephony_dtmf"]
        assert logged == [call("telephony_dtmf", provider="twilio")] * 3

    def test_live_pipeline_resamples_to_the_session_rate(self, monkeypatch, tmp_path) -> None:
        # Bugbot: build_voice_session pins a paced live session to 24 kHz (as
        # LiveKit/WebRTC do) but the bridge kept resampling with the configured
        # 16 kHz — line audio clocked wrong both ways. Fake the session at the
        # boundary; everything else (start frame, μ-law, resamplers) is real.
        pytest.importorskip("av")
        from timbal.voice import AudioOutput, SessionEnded, SessionStarted
        from timbal.voice.providers import AudioInputConfig as _In

        received: list[bytes] = []

        class _FakeLive:
            audio_input = _In(sample_rate=24_000)
            session_id = "abc"
            recording_meta = None
            closed = False

            async def run(self, audio_in):
                yield SessionStarted()
                async for chunk in audio_in:
                    received.append(chunk)
                    # Echo 100 ms of 24 kHz PCM per uplink chunk so the downlink
                    # resampler runs too (4800 bytes @ 24k → ~800 μ-law bytes).
                    yield AudioOutput(data=b"\x00\x10" * 2400)
                yield SessionEnded()

            async def close(self):
                self.closed = True

        def _fake_build(*_args, **kw):
            assert kw["playback_tracker"].bytes_per_second == 24_000 * 2
            return _FakeLive(), {"pipeline": "live"}

        # telephony imports it inside serve_media_ws → patch the source module.
        monkeypatch.setattr("timbal.server.voice.build_voice_session", _fake_build)
        app = _setup_app(monkeypatch, tmp_path, _make_manual_stt_class(), _make_tts_class(_TTS_CHUNK))

        # 40 ms of μ-law silence @ 8k → 640 PCM bytes → 1920 bytes at 24 kHz.
        payload = base64.b64encode(b"\xff" * 320).decode()
        with TestClient(app) as client:
            # voice_config is built in the lifespan; the agent's says live.
            app.state.voice_config = app.state.voice_config.model_copy(update={"pipeline": "live"})
            ws = client.websocket_connect("/voice/twilio/stream").__enter__()
            ws.send_json({"event": "connected"})
            ws.send_json(_twilio_start_frame())
            ws.send_json({
                "event": "media",
                "streamSid": "MZ_test_stream",
                "media": {"track": "inbound", "chunk": "1", "timestamp": "5", "payload": payload},
            })
            ws.send_json({"event": "stop", "streamSid": "MZ_test_stream", "stop": {}})
            frames = _collect_frames(ws)
            ws.__exit__(None, None, None)

        pushed = b"".join(received)
        assert 1800 <= len(pushed) <= 2000, len(pushed)  # 24 kHz, not 16 kHz (~1280)
        media = [f for f in frames if f["event"] == "media"]
        total_ulaw = sum(len(base64.b64decode(f["media"]["payload"])) for f in media)
        # 100 ms at 24 kHz → 100 ms of μ-law at 8 kHz (~800 bytes), not 24k/16k·100 ms (~1200).
        assert 700 <= total_ulaw <= 900, total_ulaw

    def test_outbound_track_media_is_ignored(self, monkeypatch, tmp_path) -> None:
        pytest.importorskip("av")
        stt_cls = _make_manual_stt_class()
        app = _setup_app(monkeypatch, tmp_path, stt_cls, _make_tts_class(_TTS_CHUNK))

        payload = base64.b64encode(b"\xff" * 320).decode()
        with TestClient(app) as client, client.websocket_connect("/voice/twilio/stream") as ws:
            ws.send_json(_twilio_start_frame())
            ws.send_json({
                "event": "media",
                "streamSid": "MZ_test_stream",
                "media": {"track": "outbound", "payload": payload},
            })
            ws.send_json({"event": "stop", "streamSid": "MZ_test_stream", "stop": {}})
            _collect_frames(ws)

        assert stt_cls.pushed == []

    def test_no_start_frame_closes_socket(self, monkeypatch, tmp_path) -> None:
        stt_cls = _make_stt_class([])
        app = _setup_app(monkeypatch, tmp_path, stt_cls, _make_tts_class(_TTS_CHUNK))

        with TestClient(app) as client, client.websocket_connect("/voice/twilio/stream") as ws:
            # A frame that is not a start → handshake keeps scanning; closing
            # the socket from our side must not hang the handler.
            ws.send_json({"event": "connected"})
            ws.close()

    def test_unsupported_encoding_rejected(self, monkeypatch, tmp_path) -> None:
        stt_cls = _make_stt_class([])
        app = _setup_app(monkeypatch, tmp_path, stt_cls, _make_tts_class(_TTS_CHUNK))

        frame = _twilio_start_frame()
        frame["start"]["mediaFormat"]["encoding"] = "audio/l16"
        with TestClient(app) as client, client.websocket_connect("/voice/twilio/stream") as ws:
            ws.send_json(frame)
            frames = _collect_frames(ws)
        assert frames == []  # closed without any media


class TestTelephonyCapacity:
    """A phone call is a voice session like any other. On a long-lived box it is
    the transport most likely to produce real concurrency, so the cap has to
    reach it — otherwise the ceiling is a ceiling with a hole in it."""

    def test_a_full_process_refuses_the_call(self, monkeypatch, tmp_path) -> None:
        from starlette.websockets import WebSocketDisconnect
        from timbal.server import capacity

        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        monkeypatch.setenv("TIMBAL_VOICE_MAX_CONCURRENT_SESSIONS", "1")
        capacity.reset_for_tests()
        assert capacity.acquire_session_slot()  # the box is now full

        with TestClient(app) as client:
            with pytest.raises(WebSocketDisconnect) as excinfo:  # noqa: PT012
                with client.websocket_connect("/voice/twilio/stream") as ws:
                    ws.send_json(_twilio_start_frame())
                    ws.receive_json()
        # 1013 Try Again Later: the provider is not wrong, this process is full.
        assert excinfo.value.code == 1013

    def test_the_slot_comes_back_when_the_call_ends(self, monkeypatch, tmp_path) -> None:
        from timbal.server import capacity

        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        monkeypatch.setenv("TIMBAL_VOICE_MAX_CONCURRENT_SESSIONS", "1")
        capacity.reset_for_tests()

        for _ in range(2):
            with TestClient(app) as client, client.websocket_connect("/voice/twilio/stream") as ws:
                ws.send_json(_twilio_start_frame())
                ws.send_json({"event": "stop", "streamSid": "MZ_test_stream", "stop": {}})
                _collect_frames(ws)
            # A leak here would shrink the box one call at a time until every
            # caller gets a busy signal.
            assert capacity.active_sessions() == 0


class TestTelnyxBridge:
    def test_turn_produces_media_and_marks_in_telnyx_dialect(self, monkeypatch, tmp_path) -> None:
        pytest.importorskip("av")
        stt_cls = _make_stt_class([TranscriptEvent(type="committed", text="Hello")])
        app = _setup_app(monkeypatch, tmp_path, stt_cls, _make_tts_class(_TTS_CHUNK))

        with TestClient(app) as client, client.websocket_connect("/voice/telnyx/stream") as ws:
            ws.send_json({"event": "connected", "version": "1.0.0"})
            ws.send_json(_telnyx_start_frame())
            frames = _collect_frames(ws)

        media = [f for f in frames if f["event"] == "media"]
        marks = [f for f in frames if f["event"] == "mark"]
        assert media
        assert len(marks) == len(media)
        # Telnyx client frames carry no stream id.
        assert all("stream_id" not in f and "streamSid" not in f for f in media + marks)
        # Telnyx requires >=20ms per RTP chunk (160 bytes of μ-law @8k).
        assert all(len(base64.b64decode(f["media"]["payload"])) >= 160 for f in media)

    def test_uplink_snake_case_media(self, monkeypatch, tmp_path) -> None:
        pytest.importorskip("av")
        stt_cls = _make_manual_stt_class()
        app = _setup_app(monkeypatch, tmp_path, stt_cls, _make_tts_class(_TTS_CHUNK))

        payload = base64.b64encode(b"\xff" * 320).decode()
        with TestClient(app) as client, client.websocket_connect("/voice/telnyx/stream") as ws:
            ws.send_json(_telnyx_start_frame())
            ws.send_json({
                "event": "media",
                "sequence_number": "2",
                "stream_id": "tx-stream-1",
                "media": {"track": "inbound", "chunk": 1, "timestamp": "5", "payload": payload},
            })
            ws.send_json({"event": "stop", "sequence_number": "3", "stream_id": "tx-stream-1", "stop": {}})
            _collect_frames(ws)

        assert len(b"".join(stt_cls.pushed)) > 0


# ---------------------------------------------------------------------------
# Webhooks
# ---------------------------------------------------------------------------


def _twilio_signature(url: str, params: dict[str, str], token: str) -> str:
    payload = url + "".join(k + v for k, v in sorted(params.items()))
    return base64.b64encode(hmac.new(token.encode(), payload.encode(), hashlib.sha1).digest()).decode()


class TestTwilioWebhook:
    def test_returns_twiml_pointing_at_stream_ws(self, monkeypatch, tmp_path) -> None:
        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        with TestClient(app) as client:
            r = client.post(
                "/voice/twilio/incoming",
                data={"CallSid": "CA123", "From": "+15550001111", "To": "+15550002222"},
            )
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/xml")
        assert "<Connect><Stream url=" in r.text
        assert "ws://testserver/voice/twilio/stream" in r.text
        # Caller metadata tunnels through custom parameters.
        assert '<Parameter name="from" value="+15550001111" />' in r.text
        assert '<Parameter name="call_sid" value="CA123" />' in r.text

    def test_identity_query_joins_from_to_parameters(self, monkeypatch, tmp_path) -> None:
        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        with TestClient(app) as client:
            r = client.post(
                "/voice/twilio/incoming?rep_id=R001&task=eod_checkin",
                data={"CallSid": "CA123", "From": "+15550001111", "To": "+15550002222"},
            )
        assert '<Parameter name="rep_id" value="R001" />' in r.text
        assert '<Parameter name="task" value="eod_checkin" />' in r.text
        assert '<Parameter name="from" value="+15550001111" />' in r.text

    def test_https_proxy_yields_wss_url(self, monkeypatch, tmp_path) -> None:
        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        with TestClient(app) as client:
            r = client.post(
                "/voice/twilio/incoming",
                data={"CallSid": "CA123"},
                headers={"x-forwarded-proto": "https", "x-forwarded-host": "phone.example.com"},
            )
        assert "wss://phone.example.com/voice/twilio/stream" in r.text

    def test_signature_enforced_when_token_set(self, monkeypatch, tmp_path) -> None:
        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "secret-token")
        params = {"CallSid": "CA123", "From": "+15550001111"}
        good = _twilio_signature("http://testserver/voice/twilio/incoming", params, "secret-token")

        with TestClient(app) as client:
            ok = client.post("/voice/twilio/incoming", data=params, headers={"X-Twilio-Signature": good})
            bad = client.post("/voice/twilio/incoming", data=params, headers={"X-Twilio-Signature": "nope"})
            missing = client.post("/voice/twilio/incoming", data=params)
        assert ok.status_code == 200
        assert bad.status_code == 403
        assert missing.status_code == 403


class TestTelnyxWebhook:
    def test_returns_texml_with_rtp_mode(self, monkeypatch, tmp_path) -> None:
        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        with TestClient(app) as client:
            r = client.post("/voice/telnyx/incoming", data={"CallSid": "CC123"})
        assert r.status_code == 200
        assert "ws://testserver/voice/telnyx/stream" in r.text
        assert 'bidirectionalMode="rtp"' in r.text
        assert 'bidirectionalCodec="PCMU"' in r.text

    def test_identity_query_becomes_texml_parameters(self, monkeypatch, tmp_path) -> None:
        """``rep_id`` / ``task`` on our webhook URL ride TeXML Parameters.

        Random query keys (and ``rev``) must not — they are not identity and
        must not become start-frame custom_parameters.
        """
        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        with TestClient(app) as client:
            r = client.post(
                "/voice/telnyx/incoming?rev=main&rep_id=R001&task=eod_checkin&evil=dropme",
                data={"CallSid": "CC123"},
            )
        assert r.status_code == 200
        assert '<Parameter name="rep_id" value="R001" />' in r.text
        assert '<Parameter name="task" value="eod_checkin" />' in r.text
        assert "evil" not in r.text
        assert 'name="rev"' not in r.text

    def test_ed25519_signature_enforced_when_key_set(self, monkeypatch, tmp_path) -> None:
        crypto = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        priv = crypto.Ed25519PrivateKey.generate()
        pub_b64 = base64.b64encode(priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()

        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        monkeypatch.setenv("TELNYX_PUBLIC_KEY", pub_b64)

        body = b"CallSid=CC123&From=%2B13120000001"
        timestamp = "1700000000"
        signature = base64.b64encode(priv.sign(f"{timestamp}|".encode() + body)).decode()

        with TestClient(app) as client:
            ok = client.post(
                "/voice/telnyx/incoming",
                content=body,
                headers={
                    "content-type": "application/x-www-form-urlencoded",
                    "telnyx-signature-ed25519": signature,
                    "telnyx-timestamp": timestamp,
                },
            )
            bad = client.post(
                "/voice/telnyx/incoming",
                content=body,
                headers={
                    "content-type": "application/x-www-form-urlencoded",
                    "telnyx-signature-ed25519": base64.b64encode(b"\x00" * 64).decode(),
                    "telnyx-timestamp": timestamp,
                },
            )
        assert ok.status_code == 200
        assert bad.status_code == 403

    def test_missing_cryptography_fails_closed(self, monkeypatch) -> None:
        """Key set + cryptography unimportable must reject, not bypass auth."""
        import sys

        from timbal.server.telephony import _telnyx_signature_ok

        monkeypatch.setitem(sys.modules, "cryptography.exceptions", None)
        assert _telnyx_signature_ok(b"body", "123", base64.b64encode(b"\x00" * 64).decode(), "notakey") is False


class TestUlawWire:
    def test_media_payload_is_valid_ulaw(self, monkeypatch, tmp_path) -> None:
        """The downlink payload must decode to real PCM (sanity vs base64 PCM)."""
        pytest.importorskip("av")
        stt_cls = _make_stt_class([TranscriptEvent(type="committed", text="Hello")])
        # Loud constant tone so μ-law bytes are far from the 0xFF silence code.
        loud = (16_000).to_bytes(2, "little", signed=True) * 1600
        app = _setup_app(monkeypatch, tmp_path, stt_cls, _make_tts_class(loud))

        with TestClient(app) as client, client.websocket_connect("/voice/twilio/stream") as ws:
            ws.send_json(_twilio_start_frame())
            frames = _collect_frames(ws)

        media = [f for f in frames if f["event"] == "media"]
        assert media
        ulaw = base64.b64decode(media[0]["media"]["payload"])
        pcm = ulaw_decode(ulaw)
        values = [int.from_bytes(pcm[i : i + 2], "little", signed=True) for i in range(0, len(pcm), 2)]
        # Resampler ramps in, but the steady-state must sit near 16000.
        steady = values[len(values) // 2 :]
        assert sum(steady) / len(steady) > 10_000


class TestEmbeddedBridge:
    """``serve_media_ws`` as a library: a host that owns the socket and the
    runnable (a platform media sidecar) runs the same bridge with its own
    ``VoiceConfig`` and an ``on_session_built`` observer."""

    def test_public_names_and_aliases(self) -> None:
        from timbal.server import telephony as tel

        assert tel.dialect_for("twilio") is tel.TWILIO
        assert tel.dialect_for(" Telnyx ") is tel.TELNYX
        with pytest.raises(KeyError):
            tel.dialect_for("vonage")
        assert isinstance(tel.TWILIO, tel.TwilioDialect)
        assert isinstance(tel.TELNYX, tel.TelnyxDialect)
        # Pre-2.7.17 spellings still resolve to the same objects.
        assert tel._TWILIO is tel.TWILIO and tel._TELNYX is tel.TELNYX
        assert tel._TwilioDialect is tel.TwilioDialect
        assert tel._serve_media_ws is tel.serve_media_ws

    def test_host_supplies_defaults_and_observes_the_session(self, monkeypatch, tmp_path) -> None:
        pytest.importorskip("av")
        from timbal.server import telephony as tel
        from timbal.voice.config import RecordingConfig, VoiceConfig

        stt_cls = _make_stt_class([TranscriptEvent(type="committed", text="Hello")])
        # Same adapter mocks; the app under test is NOT timbal.server — it is
        # a host that never sets ``app.state.voice_config``.
        runnable = _host_runnable(monkeypatch, stt_cls, _make_tts_class(_TTS_CHUNK))
        seen: dict = {}
        rec_dir = tmp_path / "recordings"

        host = FastAPI()

        @host.websocket("/media/{provider}")
        async def media(ws: WebSocket, provider: str) -> None:
            await ws.accept()
            defaults = VoiceConfig(language="es", recording=RecordingConfig(dir=str(rec_dir)))

            # Async observer: a sidecar resolves tenant identity with I/O.
            async def observe(session, meta):
                await asyncio.sleep(0)
                seen["session"] = session
                seen["meta_keys"] = set(meta)
                seen["generated_id"] = session.session_id
                seen["meta_session_id_before"] = meta.get("session_id")
                session.session_id = "platform-0001"
                meta["org_id"] = "781"
                meta["transport"] = f"{provider}-via-host"

            await tel.serve_media_ws(
                ws, runnable, tel.dialect_for(provider), defaults=defaults, on_session_built=observe
            )

        with TestClient(host) as client, client.websocket_connect("/media/telnyx") as ws:
            ws.send_json({"event": "connected"})
            ws.send_json(_telnyx_start_frame())
            frames = _collect_frames(ws)

        assert [f for f in frames if f["event"] == "media"], "bridge produced no downlink"
        session = seen["session"]
        assert seen["generated_id"] and seen["generated_id"] != "platform-0001"
        assert seen["meta_session_id_before"] == seen["generated_id"]
        assert session.session_id == session.recording_meta["session_id"] == "platform-0001"
        # The observer saw the final meta and its edits landed on the session.
        assert {"transport", "call_id", "from", "to"} <= seen["meta_keys"]
        assert session.recording_meta["org_id"] == "781"
        assert session.recording_meta["transport"] == "telnyx-via-host"
        assert session.recording_meta["from"] == "+13120000001"
        # Host VoiceConfig actually reached the session (language is never in
        # recording_meta — a `.get("language", "es")` would always pass).
        assert session.audio_input.language == "es"
        # Recorder opened under the generated id, then followed the pin.
        assert (rec_dir / "platform-0001.mp3").exists()
        assert list(rec_dir.glob("*.mp3")) == [rec_dir / "platform-0001.mp3"]
        manifest = json.loads((rec_dir / "platform-0001.json").read_text())
        assert manifest["session_id"] == "platform-0001"

    def test_a_refused_pin_keeps_the_generated_id_everywhere(self, monkeypatch, tmp_path) -> None:
        """A pin the recorder cannot carry onto the file must not split the id
        across the session, the manifest and the file: it is refused (the
        hook's error is logged) and the generated uuid7 stays in force."""
        pytest.importorskip("av")
        from timbal.server import telephony as tel
        from timbal.voice.config import RecordingConfig, VoiceConfig

        stt_cls = _make_stt_class([TranscriptEvent(type="committed", text="Hello")])
        runnable = _host_runnable(monkeypatch, stt_cls, _make_tts_class(_TTS_CHUNK))
        seen: dict = {}
        rec_dir = tmp_path / "recordings"
        host = FastAPI()

        @host.websocket("/media")
        async def media(ws: WebSocket) -> None:
            await ws.accept()
            defaults = VoiceConfig(recording=RecordingConfig(dir=str(rec_dir)))

            def pin_badly(session, meta):  # noqa: ARG001 - the hook shape
                seen["session"] = session
                session.session_id = "../escape"

            await tel.serve_media_ws(ws, runnable, tel.TWILIO, defaults=defaults, on_session_built=pin_badly)

        with TestClient(host) as client, client.websocket_connect("/media") as ws:
            ws.send_json(_twilio_start_frame())
            frames = _collect_frames(ws)

        assert [f for f in frames if f["event"] == "media"], "bridge produced no downlink"
        session = seen["session"]
        generated = session.session_id
        assert generated != "../escape"
        assert session.recording_meta["session_id"] == generated
        assert [p.name for p in sorted(rec_dir.iterdir())] == [f"{generated}.json", f"{generated}.mp3"]
        manifest = json.loads((rec_dir / f"{generated}.json").read_text())
        assert manifest["session_id"] == generated

    def test_a_failing_observer_never_ends_the_call(self, monkeypatch) -> None:
        pytest.importorskip("av")
        from timbal.server import telephony as tel

        stt_cls = _make_stt_class([TranscriptEvent(type="committed", text="Hello")])
        runnable = _host_runnable(monkeypatch, stt_cls, _make_tts_class(_TTS_CHUNK))
        host = FastAPI()

        @host.websocket("/media")
        async def media(ws: WebSocket) -> None:
            await ws.accept()

            def boom(session, meta):  # noqa: ARG001 - the hook shape, deliberately failing
                raise RuntimeError("observer bug")

            await tel.serve_media_ws(ws, runnable, tel.TWILIO, on_session_built=boom)

        with TestClient(host) as client, client.websocket_connect("/media") as ws:
            ws.send_json(_twilio_start_frame())
            frames = _collect_frames(ws)
        assert [f for f in frames if f["event"] == "media"]


class TestCallContext:
    def test_leftover_custom_not_in_config_keys(self) -> None:
        from timbal.server.telephony import _CONFIG_PARAM_KEYS, _call_context_from_start

        info = {"from": "+1555", "to": "+1666", "call_id": "CA1"}
        custom = {
            "rep_id": "R001",
            "task": "eod_checkin",
            "greeting": "Hey",
            "stt_provider": "deepgram",
            "turn_detector": "heuristic",
        }
        ctx = _call_context_from_start(info, custom)
        assert ctx["rep_id"] == "R001"
        assert ctx["task"] == "eod_checkin"
        assert ctx["from"] == "+1555"
        assert ctx["to"] == "+1666"
        assert ctx["call_id"] == "CA1"
        for key in _CONFIG_PARAM_KEYS:
            assert key not in ctx

    def test_info_fallbacks_do_not_clobber_custom(self) -> None:
        from timbal.server.telephony import _call_context_from_start

        ctx = _call_context_from_start(
            {"from": "+info", "to": "+info-to", "call_id": "info-id"},
            {"from": "+custom", "rep_id": "R2"},
        )
        assert ctx["from"] == "+custom"
        assert ctx["to"] == "+info-to"
        assert ctx["call_id"] == "info-id"
        assert ctx["rep_id"] == "R2"

    def test_identity_params_allowlist(self) -> None:
        from timbal.server.telephony import _identity_params

        assert _identity_params({"rep_id": "R001", "task": "eod_checkin", "rev": "main", "evil": "x"}) == {
            "rep_id": "R001",
            "task": "eod_checkin",
        }
        assert _identity_params({"rev": "main"}) == {}
        assert _identity_params(None) == {}

    def test_identity_params_are_configurable(self, monkeypatch) -> None:
        """The allowlist is the only thing between a query string and the
        prompt, so it is env-owned — never widened from the wire."""
        from timbal.server.telephony import _identity_params

        monkeypatch.setenv("TIMBAL_VOICE_IDENTITY_PARAMS", "tenant, agent_id")
        assert _identity_params({"tenant": "acme", "agent_id": "A1", "rep_id": "R001"}) == {
            "tenant": "acme",
            "agent_id": "A1",
        }

    def test_blank_identity_env_keeps_the_defaults(self, monkeypatch) -> None:
        from timbal.server.telephony import _identity_params

        monkeypatch.setenv("TIMBAL_VOICE_IDENTITY_PARAMS", " , ")
        assert _identity_params({"rep_id": "R001"}) == {"rep_id": "R001"}


# ---------------------------------------------------------------------------
# Transfers
# ---------------------------------------------------------------------------

_DIAL = '<?xml version="1.0" encoding="UTF-8"?><Response><Dial><Number>+34930000000</Number></Dial></Response>'


def _provider_api(monkeypatch: pytest.MonkeyPatch, status: int = 200, on_request=None) -> list[httpx.Request]:
    """Stand in for the providers' REST APIs: every request a transfer sends lands in the returned list."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if on_request is not None:
            on_request(request)
        return httpx.Response(status, json={"status": "in-progress"} if status < 300 else {"message": "not allowed"})

    monkeypatch.setattr(
        "timbal.server.telephony._http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    return requests


def _form(request: httpx.Request) -> dict[str, str]:
    return dict(parse_qsl(request.content.decode()))


def _no_provider_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("TWILIO_AUTH_TOKEN", "TWILIO_ACCOUNT_SID", "TELNYX_API_KEY", "TELNYX_ACCOUNT_SID"):
        monkeypatch.delenv(key, raising=False)


class TestCallTransfer:
    """``session.transfer_call`` on a phone call: the bridge gives the session the provider's way to do it."""

    def test_twilio_updates_the_call_with_dial_twiml(self, monkeypatch) -> None:
        from timbal.server import telephony as tel

        _no_provider_credentials(monkeypatch)
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
        requests = _provider_api(monkeypatch)
        transfer = tel.TWILIO.transferer(tel.TWILIO.start_info(_twilio_start_frame()))
        assert transfer is not None

        asyncio.run(transfer("+34930000000"))

        [request] = requests
        assert request.method == "POST"
        assert str(request.url) == "https://api.twilio.com/2010-04-01/Accounts/AC_test/Calls/CA_test_call.json"
        assert request.headers["authorization"] == "Basic " + base64.b64encode(b"AC_test:tok").decode()
        assert _form(request) == {"Twiml": _DIAL}

    def test_telnyx_updates_the_texml_call_the_webhook_named(self, monkeypatch) -> None:
        """Not Call Control's ``actions/transfer``: the call is run by TeXML, and is named by the webhook's ids."""
        from timbal.server import telephony as tel

        _no_provider_credentials(monkeypatch)
        monkeypatch.setenv("TELNYX_API_KEY", "KEY_test")
        requests = _provider_api(monkeypatch)
        frame = _telnyx_start_frame()
        frame["start"]["custom_parameters"] |= {"call_sid": "v3:abc_DEF-1", "account_sid": "f5586561-acc"}
        transfer = tel.TELNYX.transferer(tel.TELNYX.start_info(frame))
        assert transfer is not None

        asyncio.run(transfer("+34930000000"))

        [request] = requests
        assert request.method == "POST"
        assert str(request.url) == "https://api.telnyx.com/v2/texml/Accounts/f5586561-acc/Calls/v3:abc_DEF-1"
        assert request.headers["authorization"] == "Bearer KEY_test"
        assert _form(request) == {"Texml": _DIAL}

    def test_telnyx_stream_started_elsewhere_uses_the_call_control_id_and_the_configured_account(
        self, monkeypatch
    ) -> None:
        from timbal.server import telephony as tel

        _no_provider_credentials(monkeypatch)
        monkeypatch.setenv("TELNYX_API_KEY", "KEY_test")
        info = tel.TELNYX.start_info(_telnyx_start_frame())
        assert tel.TELNYX.transferer(info) is None, "no account to ask: the start frame does not carry it"

        monkeypatch.setenv("TELNYX_ACCOUNT_SID", "acc-from-env")
        requests = _provider_api(monkeypatch)
        asyncio.run(tel.TELNYX.transferer(info)("+34930000000"))
        assert str(requests[0].url) == "https://api.telnyx.com/v2/texml/Accounts/acc-from-env/Calls/v2:CC_test"

    def test_a_sip_address_is_dialled_as_one_and_escaped(self) -> None:
        from timbal.server.telephony import _dial_xml

        assert "<Dial><Sip>sip:cola@pbx.example?x=1&amp;y=2</Sip></Dial>" in _dial_xml(" sip:cola@pbx.example?x=1&y=2 ")
        assert "<Dial><Number>+34 &lt;930&gt;</Number></Dial>" in _dial_xml("+34 <930>")

    def test_without_credentials_there_is_no_transfer(self, monkeypatch) -> None:
        from timbal.server import telephony as tel

        _no_provider_credentials(monkeypatch)
        assert tel.TWILIO.transferer(tel.TWILIO.start_info(_twilio_start_frame())) is None
        assert tel.TELNYX.transferer(tel.TELNYX.start_info(_telnyx_start_frame())) is None

    def test_a_refused_transfer_raises_with_what_the_provider_said(self, monkeypatch) -> None:
        from timbal.server import telephony as tel

        _no_provider_credentials(monkeypatch)
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
        _provider_api(monkeypatch, status=422)
        transfer = tel.TWILIO.transferer(tel.TWILIO.start_info(_twilio_start_frame()))

        with pytest.raises(RuntimeError, match="Twilio refused the transfer: HTTP 422.*not allowed"):
            asyncio.run(transfer("+34930000000"))

    def test_telnyx_webhook_passes_on_the_ids_a_transfer_needs(self, monkeypatch, tmp_path) -> None:
        app = _setup_app(monkeypatch, tmp_path, _make_stt_class([]), _make_tts_class(_TTS_CHUNK))
        with TestClient(app) as client:
            r = client.post("/voice/telnyx/incoming", data={"CallSid": "v3:abc", "AccountSid": "f5586561-acc"})
        assert '<Parameter name="call_sid" value="v3:abc" />' in r.text
        assert '<Parameter name="account_sid" value="f5586561-acc" />' in r.text

    def test_the_account_is_not_part_of_the_call_context(self) -> None:
        from timbal.server.telephony import _call_context_from_start

        ctx = _call_context_from_start({"call_id": "v2:CC"}, {"account_sid": "f5586561-acc", "call_sid": "v3:abc"})
        assert ctx == {"call_sid": "v3:abc", "call_id": "v2:CC"}

    def test_the_bridge_gives_the_session_its_transferer_and_a_host_may_set_its_own(self, monkeypatch) -> None:
        pytest.importorskip("av")
        from timbal.server import telephony as tel

        _no_provider_credentials(monkeypatch)
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
        stt_cls = _make_stt_class([TranscriptEvent(type="committed", text="Hello")])
        runnable = _host_runnable(monkeypatch, stt_cls, _make_tts_class(_TTS_CHUNK))
        seen: dict = {}
        host = FastAPI()

        async def own(to: str) -> None:  # noqa: ARG001 - a host's own way to transfer
            return None

        @host.websocket("/media/{who}")
        async def media(ws: WebSocket, who: str) -> None:
            await ws.accept()

            def observe(session, meta):  # noqa: ARG001 - the hook shape
                seen[who] = (session.can_transfer, session.call_transferer)
                if who == "host":
                    session.call_transferer = own
                seen[f"{who}_session"] = session

            await tel.serve_media_ws(ws, runnable, tel.TWILIO, on_session_built=observe)

        with TestClient(host) as client:
            for who in ("bridge", "host"):
                with client.websocket_connect(f"/media/{who}") as ws:
                    ws.send_json(_twilio_start_frame())
                    _collect_frames(ws)

        can_transfer, transferer = seen["bridge"]
        assert can_transfer and transferer is not None
        assert seen["host_session"].call_transferer is own

    def test_a_call_is_transferred_after_the_handoff_has_gone_out(self, monkeypatch) -> None:
        """End to end on the bridge: the tool asks, the sentence is sent down the line, and only then is the
        provider asked to dial. Then the stream is closed. (That the session waits for playback, not only for
        the audio to be sent, is ``tests/voice/test_call_end.py``, with a tracker the test controls.)"""
        pytest.importorskip("av")
        from timbal import Agent
        from timbal.core.test_model import TestModel
        from timbal.server import telephony as tel
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message
        from timbal.voice import current_voice_session

        _no_provider_credentials(monkeypatch)
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
        order: list[str] = []
        requests = _provider_api(monkeypatch, on_request=lambda _request: order.append("dial"))
        outcomes: list[asyncio.Future] = []

        class _OpenLineSTT(SpeechToText):
            """One utterance, then the line stays open until the session closes it."""

            def __init__(self, api_key=None):
                self._closed = asyncio.Event()

            async def connect(self, config: AudioInputConfig) -> None:
                pass

            async def push_audio(self, chunk: bytes) -> None:
                pass

            async def commit(self) -> None:
                pass

            async def events(self) -> AsyncIterator[TranscriptEvent]:
                yield TranscriptEvent(type="committed", text="Quiero hablar con una persona.")
                await self._closed.wait()

            async def close(self) -> None:
                self._closed.set()

        async def transfer() -> str:
            outcomes.append(current_voice_session().transfer_call("+34930000000"))
            return "ok"

        for k in VOICE_ENV_KEYS:
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr("timbal.voice.elevenlabs.ElevenLabsRealtimeSTT", _OpenLineSTT)
        monkeypatch.setattr("timbal.voice.elevenlabs.ElevenLabsStreamTTS", _make_tts_class(_TTS_CHUNK))
        asks = Message(
            role="assistant", content=[ToolUseContent(id="c1", name="transfer", input={})], stop_reason="tool_use"
        )
        runnable = Agent(
            name="phone_transfer", model=TestModel(responses=[asks, "Le paso con un compañero."]), tools=[transfer]
        )
        host = FastAPI()

        @host.websocket("/media")
        async def media(ws: WebSocket) -> None:
            await ws.accept()
            await tel.serve_media_ws(ws, runnable, tel.TWILIO)

        with TestClient(host) as client, client.websocket_connect("/media") as ws:
            ws.send_json(_twilio_start_frame())
            while True:
                try:
                    frame = ws.receive_json()
                except Exception:
                    break
                order.append(frame["event"])
                if frame["event"] == "mark":  # the provider's echo: everything up to here has played
                    ws.send_json({"event": "mark", "streamSid": "MZ_test_stream", "mark": frame["mark"]})

        [request] = requests
        assert str(request.url).endswith("/Accounts/AC_test/Calls/CA_test_call.json")
        assert _form(request) == {"Twiml": _DIAL}
        assert "media" in order and order.index("dial") > max(i for i, e in enumerate(order) if e == "media")
        assert [outcome.result() for outcome in outcomes] == ["transferred"]
