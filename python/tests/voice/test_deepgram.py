"""Deepgram STT providers: message → TranscriptEvent mapping, URI building, resolve_stt.

No live API calls — messages are fed straight into ``_handle_message`` and the
event queue is drained, mirroring how the receive loop feeds ``events()``.
"""

from __future__ import annotations

import asyncio
import collections
import itertools
import json
import random
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from structlog.testing import capture_logs
from timbal.voice import AudioInputConfig, deepgram
from timbal.voice.deepgram import (
    _AUDIO_FLUSH_BYTES,
    DEFAULT_FLUX_MODEL,
    DEFAULT_NOVA_MODEL,
    DeepgramFluxSTT,
    DeepgramNovaSTT,
    effective_stt_model,
    is_flux_model,
    resolve_stt,
    stt_provider_id,
)
from timbal.voice.elevenlabs import ElevenLabsRealtimeSTT
from timbal.voice.munsit import MunsitStreamSTT


def _drain(stt) -> list:
    events = []
    while not stt._queue.empty():
        events.append(stt._queue.get_nowait())
    return events


def _flux_turn_info(event: str, transcript: str = "hello there", **kw) -> dict:
    return {
        "type": "TurnInfo",
        "event": event,
        "transcript": transcript,
        "turn_index": 0,
        "end_of_turn_confidence": 0.9,
        **kw,
    }


class _FakeWs:
    def __init__(self) -> None:
        self.sent: list = []

    async def send(self, payload) -> None:
        self.sent.append(payload)


class _SlowFakeWs:
    """WS that yields during send so concurrent callers can race without a lock."""

    def __init__(self) -> None:
        self.sent: list = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def send(self, payload) -> None:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.02)
        self.sent.append(payload)
        self.in_flight -= 1


class TestWireSendSerialization:
    async def test_threshold_push_and_flush_serialize_sends(self) -> None:
        """push_audio and _flush_audio must not await ``_ws.send`` concurrently.

        Regression: buffer lock used to release before send, so the flush loop
        and a threshold push could interleave PCM frames on one socket.
        """
        stt = DeepgramNovaSTT()
        ws = _SlowFakeWs()
        stt._ws = ws
        frame = b"\xab" * _AUDIO_FLUSH_BYTES

        async def _pushes() -> None:
            await stt.push_audio(frame)
            await stt.push_audio(frame)

        async def _flushes() -> None:
            for _ in range(6):
                await stt._flush_audio()
                await asyncio.sleep(0.005)

        await asyncio.gather(_pushes(), _flushes())
        assert ws.max_in_flight == 1
        assert ws.sent == [frame, frame]

    async def test_flush_drains_remainder_after_threshold_push(self) -> None:
        stt = DeepgramFluxSTT()
        ws = _FakeWs()
        stt._ws = ws
        frame = b"\x11" * _AUDIO_FLUSH_BYTES
        remainder = b"\x22" * 100
        await stt.push_audio(frame + remainder)
        assert ws.sent == [frame + remainder]  # one threshold send of all buffered
        # Small chunk under threshold sits until flush.
        await stt.push_audio(b"\x33" * 50)
        assert len(ws.sent) == 1
        await stt._flush_audio()
        assert ws.sent[-1] == b"\x33" * 50


class TestFluxEventMapping:
    async def test_update_and_start_of_turn_are_partials(self) -> None:
        stt = DeepgramFluxSTT()
        await stt._handle_message(_flux_turn_info("StartOfTurn", "hi"))
        await stt._handle_message(_flux_turn_info("Update", "hi there"))
        events = _drain(stt)
        assert [(e.type, e.text) for e in events] == [("partial", "hi"), ("partial", "hi there")]

    async def test_end_of_turn_is_committed(self) -> None:
        stt = DeepgramFluxSTT()
        await stt._handle_message(_flux_turn_info("EndOfTurn", "tell me a story."))
        events = _drain(stt)
        assert [(e.type, e.text) for e in events] == [("committed", "tell me a story.")]

    async def test_end_of_turn_carries_the_language_flux_multi_heard(self) -> None:
        """``languages`` as ``flux-general-multi`` sent it on 2026-11-28. English-only Flux sends none."""
        stt = DeepgramFluxSTT()
        heard = {"languages": ["es"], "languages_hinted": []}
        await stt._handle_message(_flux_turn_info("Update", "Hola, buenos", **heard))
        await stt._handle_message(_flux_turn_info("EndOfTurn", "Hola, buenos días.", **heard))
        await stt._handle_message(_flux_turn_info("EndOfTurn", "Hello there."))
        assert [(e.type, e.language) for e in _drain(stt)] == [
            ("partial", None),
            ("committed", "es"),
            ("committed", None),
        ]

    async def test_eager_events_are_predictions_not_commits(self) -> None:
        stt = DeepgramFluxSTT()
        await stt._handle_message(_flux_turn_info("EagerEndOfTurn", "tell me a story"))
        await stt._handle_message(_flux_turn_info("TurnResumed", "tell me a story about"))
        events = _drain(stt)
        assert [(e.type, e.text, e.confidence) for e in events] == [
            ("eager", "tell me a story", 0.9),
            ("resumed", "tell me a story about", 0.9),
        ]

    async def test_turn_resumed_without_text_is_still_an_event(self) -> None:
        stt = DeepgramFluxSTT()
        await stt._handle_message(_flux_turn_info("TurnResumed", ""))
        events = _drain(stt)
        assert [(e.type, e.text) for e in events] == [("resumed", "")]

    async def test_eager_suppressed_does_not_call_listener(self) -> None:
        stt = DeepgramFluxSTT()
        seen: list[str] = []
        stt.on_eager_end_of_turn = seen.append
        stt.eager_suppressed = True
        await stt._handle_message(_flux_turn_info("EagerEndOfTurn", "415 555"))
        assert seen == []
        assert stt.eager_suppressed_count == 1
        assert _drain(stt) == []
        stt.eager_suppressed = False
        await stt._handle_message(_flux_turn_info("EagerEndOfTurn", "415 555 1212"))
        assert seen == ["415 555 1212"]
        # The session still sees the prediction. The listener is an extra hook,
        # not a replacement for the eager event.
        events = _drain(stt)
        assert [(e.type, e.text) for e in events] == [("eager", "415 555 1212")]

    async def test_configure_turn_clamps_and_nests_thresholds(self) -> None:
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=2.0, eot_timeout_ms=10, eager_eot_threshold=0.95, patient=True)
        payload = json.loads(stt._ws.sent[-1])
        assert payload["type"] == "Configure"
        assert payload["thresholds"]["eot_threshold"] == 1.0
        assert payload["thresholds"]["eot_timeout_ms"] == 500
        # Eager cannot exceed eot_threshold, and 0.95 is above the 0.9 cap
        # before the eot clamp. 1.0 eot still leaves eager at its own max.
        assert payload["thresholds"]["eager_eot_threshold"] == 0.9
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live is True
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live is False
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt._handle_message({"type": "ConfigureFailure", "description": "nope"})
        # Rejected: Flux keeps the thresholds of the last Configure it accepted.
        assert stt.patient_thresholds_live is False

    async def test_a_configure_waits_for_the_ack_of_the_one_in_flight(self) -> None:
        # Flux rejects a second Configure before the first is acked. Live, the
        # rejected one was the restore, and the socket stayed patient.
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        stt._input_config = AudioInputConfig(model="flux-general-multi")
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt.configure_turn(eot_threshold=0.9, eot_timeout_ms=2200, patient=True)
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await stt.update_keyterms(["Norte Market"])
        assert len(stt._ws.sent) == 1
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live is True
        sent = [json.loads(raw) for raw in stt._ws.sent]
        assert len(sent) == 2
        assert sent[1]["thresholds"] == {"eot_threshold": 0.8, "eot_timeout_ms": 2000}
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live is False
        sent = [json.loads(raw) for raw in stt._ws.sent]
        assert sent[2] == {"type": "Configure", "keyterms": ["Norte Market"]}
        await stt._handle_message({"type": "ConfigureFailure", "description": "nope"})
        assert stt.patient_thresholds_live is False
        assert len(stt._ws.sent) == 3

    async def test_configure_cancelled_before_the_wire_never_waits_for_an_answer(self) -> None:
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        async with stt._wire_lock:
            send = asyncio.create_task(stt.configure_turn(eot_threshold=1.0, patient=True))
            await asyncio.sleep(0)
            send.cancel()
            with pytest.raises(asyncio.CancelledError):
                await send
        assert await stt.configure_turn(eot_threshold=0.8)
        assert [json.loads(raw)["thresholds"] for raw in stt._ws.sent] == [{"eot_threshold": 0.8}]
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt._configure_unanswered == 0

    async def test_configure_waiting_for_audio_cannot_overwrite_a_later_patch(self) -> None:
        started, release = asyncio.Event(), asyncio.Event()

        class Draining(_FakeWs):
            async def send(self, payload) -> None:
                await super().send(payload)
                started.set()
                await release.wait()

        stt = DeepgramFluxSTT()
        stt._ws = Draining()
        async with stt._wire_lock:
            first = asyncio.create_task(stt.configure_turn(eot_threshold=0.7))
            second = asyncio.create_task(stt.configure_turn(eot_threshold=0.8))
            await asyncio.sleep(0)
        await asyncio.wait_for(started.wait(), timeout=2.0)
        third = asyncio.create_task(stt.configure_turn(eot_threshold=0.9))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(first, second, third)
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert [json.loads(raw)["thresholds"]["eot_threshold"] for raw in stt._ws.sent] == [0.7, 0.9]
        await stt._handle_message({"type": "ConfigureSuccess"})

    async def test_configure_cancelled_during_drain_keeps_its_answer_window(self) -> None:
        sent = asyncio.Event()

        class Draining(_FakeWs):
            async def send(self, payload) -> None:
                await super().send(payload)
                sent.set()
                await asyncio.Event().wait()

        stt = DeepgramFluxSTT()
        stt._ws = Draining()
        send = asyncio.create_task(stt.configure_turn(eot_threshold=1.0, patient=True))
        await asyncio.wait_for(sent.wait(), timeout=2.0)
        send.cancel()
        with pytest.raises(asyncio.CancelledError):
            await send
        assert stt._configure_timeout is not None
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live
        assert stt._configure_unanswered == 0

    @pytest.mark.parametrize("patient", [True, False])
    async def test_waiting_threshold_patches_keep_other_fields(self, patient) -> None:
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        stt._input_config = AudioInputConfig(model="flux-general-multi")
        await stt.update_keyterms(["Acme"])
        eot = 1.0 if patient else 0.8
        await stt.configure_turn(eager_eot_threshold=0.9, eot_timeout_ms=2000)
        await stt.configure_turn(eot_threshold=eot, patient=patient)
        await stt.configure_turn(eot_timeout_ms=3000)
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert json.loads(stt._ws.sent[-1])["thresholds"] == {
            "eot_threshold": eot,
            "eager_eot_threshold": min(0.9, eot),
            "eot_timeout_ms": 3000,
        }
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live is patient

    async def test_restore_retry_merges_with_a_queued_timeout_change(self) -> None:
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=1.0, patient=True)
        await stt._handle_message({"type": "ConfigureSuccess"})
        await stt.configure_turn(eot_timeout_ms=2500)
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000)
        await stt.configure_turn(eot_timeout_ms=3000)
        await stt._handle_message({"type": "ConfigureFailure", "description": "invalid"})
        assert json.loads(stt._ws.sent[-1])["thresholds"] == {"eot_threshold": 0.8, "eot_timeout_ms": 3000}
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert not stt.patient_thresholds_live

    async def test_a_failed_send_does_not_block_later_configures(self) -> None:
        class _BrokenOnceWs(_FakeWs):
            broken = True

            async def send(self, payload) -> None:
                if self.broken:
                    self.broken = False
                    raise ConnectionError("socket gone")
                await super().send(payload)

        stt = DeepgramFluxSTT()
        stt._ws = _BrokenOnceWs()
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        assert stt._configure_inflight is None
        assert stt.patient_thresholds_live is False
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        assert [json.loads(raw)["thresholds"]["eot_threshold"] for raw in stt._ws.sent] == [0.8]

    async def test_a_lost_ack_releases_the_queue(self, monkeypatch) -> None:
        from timbal.voice import deepgram

        monkeypatch.setattr(deepgram, "_CONFIGURE_ACK_TIMEOUT_SECS", 0.05)
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        assert len(stt._ws.sent) == 1
        await asyncio.sleep(0.12)
        assert len(stt._ws.sent) == 2
        # Unknown whether the first one applied: the recorded state does not move.
        assert stt.patient_thresholds_live is False
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live is False
        await stt.close()

    async def test_a_late_answer_is_not_taken_for_the_next_update(self, monkeypatch) -> None:
        # Reproduction from review: 80ms timeout, the old answer 20ms after the successor went out.
        from timbal.voice import deepgram

        monkeypatch.setattr(deepgram, "_CONFIGURE_ACK_TIMEOUT_SECS", 0.08)
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await asyncio.sleep(0.1)
        assert len(stt._ws.sent) == 2
        successor = stt._configure_inflight
        await asyncio.sleep(0.02)
        await stt._handle_message({"type": "ConfigureSuccess", "thresholds": {"eot_threshold": 1.0}})
        assert stt._configure_inflight is successor
        assert stt._configure_timeout is not None
        assert stt.patient_thresholds_live is True
        await stt._handle_message({"type": "ConfigureSuccess", "thresholds": {"eot_threshold": 0.8}})
        assert stt._configure_inflight is None
        assert stt.patient_thresholds_live is False
        await stt.close()

    async def test_an_answer_that_never_comes_does_not_hold_the_queue(self, monkeypatch) -> None:
        # Reproduction from review: the first answer is lost, only the restore's arrives.
        from timbal.voice import deepgram

        monkeypatch.setattr(deepgram, "_CONFIGURE_ACK_TIMEOUT_SECS", 0.05)
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await asyncio.sleep(0.07)
        assert len(stt._ws.sent) == 2
        await stt._handle_message({"type": "ConfigureSuccess", "thresholds": {"eot_threshold": 0.8}})
        assert stt.patient_thresholds_live is False
        await asyncio.sleep(0.15)
        assert stt._configure_unanswered == 0
        assert await stt.configure_turn(eot_threshold=0.9)
        assert len(stt._ws.sent) == 3
        assert json.loads(stt._ws.sent[-1])["thresholds"]["eot_threshold"] == 0.9
        await stt.close()

    async def _given_up_then_new_update(self, monkeypatch) -> DeepgramFluxSTT:
        from timbal.voice import deepgram

        monkeypatch.setattr(deepgram, "_CONFIGURE_ACK_TIMEOUT_SECS", 0.05)
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await asyncio.sleep(0.13)
        assert stt._configure_unanswered == 0
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000)
        assert len(stt._ws.sent) == 2
        return stt

    async def test_an_answer_after_both_windows_is_told_apart_by_its_config(self, monkeypatch) -> None:
        # Reproduction from review: the old success arrives while a newer update is in flight.
        stt = await self._given_up_then_new_update(monkeypatch)
        current = stt._configure_inflight
        await stt._handle_message({"type": "ConfigureSuccess", "thresholds": {"eot_threshold": 1.0}})
        assert stt._configure_inflight is current
        assert stt._configure_timeout is not None
        await stt._handle_message({"type": "ConfigureSuccess", "thresholds": {"eot_threshold": 0.8}})
        assert stt._configure_inflight is None
        assert stt.patient_thresholds_live is False
        await stt.close()

    async def test_a_refusal_after_both_windows_sends_the_update_again(self, monkeypatch) -> None:
        # Reproduction from review: the old failure must not drop the newer update.
        stt = await self._given_up_then_new_update(monkeypatch)
        await stt._handle_message({"type": "ConfigureFailure", "description": "invalid"})
        await asyncio.sleep(0.07)
        assert len(stt._ws.sent) == 3
        assert json.loads(stt._ws.sent[-1])["thresholds"]["eot_threshold"] == 0.8
        await stt.close()

    async def test_a_refusal_while_another_is_pending_is_sent_again_after_it(self, monkeypatch) -> None:
        from timbal.voice import deepgram

        monkeypatch.setattr(deepgram, "_CONFIGURE_ACK_TIMEOUT_SECS", 0.08)
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await asyncio.sleep(0.1)
        busy = "Too many pending `Configure` messages. Only one `Configure` message can be processed at a time."
        await stt._handle_message({"type": "ConfigureFailure", "description": busy})
        assert stt._configure_inflight is None
        assert len(stt._ws.sent) == 2
        await stt._handle_message({"type": "ConfigureSuccess", "thresholds": {"eot_threshold": 1.0}})
        assert stt.patient_thresholds_live is True
        assert len(stt._ws.sent) == 3
        assert json.loads(stt._ws.sent[-1])["thresholds"]["eot_threshold"] == 0.8
        await stt._handle_message({"type": "ConfigureSuccess", "thresholds": {"eot_threshold": 0.8}})
        assert stt.patient_thresholds_live is False
        assert stt._configure_unanswered == 0
        await stt.close()

    async def test_the_applied_thresholds_decide_patience(self) -> None:
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await stt._handle_message({"type": "ConfigureSuccess", "thresholds": {"eot_threshold": 1.0}})
        assert stt.patient_thresholds_live is True

    async def test_configure_turn_reports_a_failed_send(self) -> None:
        stt = DeepgramFluxSTT()
        assert await stt.configure_turn(eot_threshold=1.0, patient=True) is False
        stt._ws = _FakeWs()
        assert await stt.configure_turn(eot_threshold=1.0, patient=True) is True

    async def test_a_rejected_restore_stays_patient_and_retries_once(self) -> None:
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt._handle_message({"type": "ConfigureSuccess"})
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await stt._handle_message({"type": "ConfigureFailure", "description": "busy"})
        assert stt.patient_thresholds_live is True
        assert len(stt._ws.sent) == 3
        assert json.loads(stt._ws.sent[-1])["thresholds"]["eot_threshold"] == 0.8
        await stt._handle_message({"type": "ConfigureFailure", "description": "busy"})
        assert stt.patient_thresholds_live is True
        assert len(stt._ws.sent) == 3
        await stt.close()

    async def test_each_configure_answer_settles_its_own_message(self) -> None:
        """Off then on, back to back: the first answer is for "off", so patience is not live until the second."""
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live is False
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live is True

    async def test_an_answer_read_while_the_send_drains_is_matched(self) -> None:
        stt = DeepgramFluxSTT()
        stt._ws = _SlowFakeWs()
        send = asyncio.create_task(stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True))

        async def _sending() -> None:
            while stt._ws.in_flight == 0:
                await asyncio.sleep(0)

        await asyncio.wait_for(_sending(), timeout=30)
        await stt._handle_message({"type": "ConfigureSuccess"})  # answered before send() returned
        await asyncio.wait_for(send, timeout=30)
        assert stt.patient_thresholds_live is True
        assert stt._configure_inflight is None and stt._configure_unanswered == 0

    async def test_a_send_that_fails_after_its_answer_was_read_is_harmless(self) -> None:
        class _AnsweredThenFails(_SlowFakeWs):
            async def send(self, payload) -> None:
                await super().send(payload)
                raise ConnectionError("socket closed while draining")

        stt = DeepgramFluxSTT()
        stt._ws = _AnsweredThenFails()
        send = asyncio.create_task(stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True))

        async def _sending() -> None:
            while stt._ws.in_flight == 0:
                await asyncio.sleep(0)

        await asyncio.wait_for(_sending(), timeout=30)
        await stt._handle_message({"type": "ConfigureSuccess"})
        await asyncio.wait_for(send, timeout=30)  # no IndexError
        assert stt._configure_inflight is None and stt._configure_unanswered == 0
        # A later Configure is still matched to its own answer.
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await stt._handle_message({"type": "ConfigureSuccess"})
        assert stt.patient_thresholds_live is False

    async def test_a_failed_language_update_leaves_patience_live(self) -> None:
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt._handle_message({"type": "ConfigureSuccess"})
        stt._input_config = AudioInputConfig(model="flux-general-multi")
        assert await stt.update_language("es") is True
        await stt._handle_message({"type": "ConfigureFailure", "description": "bad hint"})
        assert stt.patient_thresholds_live is True
        # A failed restore leaves Flux as it was: still patient.
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await stt._handle_message({"type": "ConfigureFailure", "description": "nope"})
        assert stt.patient_thresholds_live is True

    async def test_empty_transcripts_skipped(self) -> None:
        stt = DeepgramFluxSTT()
        await stt._handle_message(_flux_turn_info("Update", ""))
        await stt._handle_message(_flux_turn_info("EndOfTurn", "  "))
        assert _drain(stt) == []

    @pytest.mark.parametrize("message_type", ["Error", "FatalError"])
    async def test_connected_ignored_fatal_error_surfaces(self, message_type) -> None:
        stt = DeepgramFluxSTT()
        await stt._handle_message({"type": "Connected", "request_id": "r1", "sequence_id": 0})
        await stt._handle_message({"type": message_type, "description": "bad auth", "code": "AUTH"})
        events = _drain(stt)
        assert len(events) == 1
        assert events[0].type == "error"
        assert "bad auth" in events[0].text

    async def test_commit_is_noop(self) -> None:
        stt = DeepgramFluxSTT()
        stt._ws = _FakeWs()
        await stt.commit()
        assert stt._ws.sent == []


class _AnswerWindows:
    """Flux ``Configure`` answer windows that run out when a test says so, not on the clock.

    Stands in for the Deepgram module's ``asyncio``: a sleep as long as an
    answer window waits for :meth:`run_out`. Everything else is asyncio's.
    """

    def __init__(self) -> None:
        self._open: dict[asyncio.Task, asyncio.Future] = {}

    def __getattr__(self, name: str):
        return getattr(asyncio, name)

    async def sleep(self, delay: float, result=None):
        if delay != deepgram._CONFIGURE_ACK_TIMEOUT_SECS:
            return await asyncio.sleep(delay, result)
        task = asyncio.current_task()
        self._open[task] = asyncio.get_running_loop().create_future()
        try:
            await self._open[task]
        finally:
            self._open.pop(task, None)
        return result

    async def run_out(self, stt: DeepgramFluxSTT) -> None:
        """The answer window open now runs out. Returns once the adapter has handled it."""
        task = stt._configure_timeout
        assert task is not None, "no answer window is open"

        async def armed() -> None:
            while task not in self._open:
                await asyncio.sleep(0)

        await asyncio.wait_for(armed(), timeout=30)
        self._open[task].set_result(None)
        await asyncio.wait_for(task, timeout=30)

    async def run_out_if_open(self, stt: DeepgramFluxSTT) -> bool:
        if stt._configure_timeout is None:
            return False
        await self.run_out(stt)
        return True


@pytest.fixture
async def flux(monkeypatch: pytest.MonkeyPatch):
    windows = _AnswerWindows()
    monkeypatch.setattr(deepgram, "asyncio", windows)
    stt = DeepgramFluxSTT()
    stt._ws = _FakeWs()
    stt._input_config = AudioInputConfig(model="flux-general-multi")
    yield stt, windows
    await stt.close()


def _applied(eot: float) -> dict:
    return {"type": "ConfigureSuccess", "thresholds": {"eot_threshold": eot}}


_REFUSED = {"type": "ConfigureFailure", "description": "invalid"}
_BUSY = {
    "type": "ConfigureFailure",
    "description": "Too many pending `Configure` messages. Only one `Configure` message can be processed at a time.",
}
# A: patience on. B: the restore. Each answer below is the one Flux sent for the message named.
_A_OK, _B_OK = _applied(1.0), _applied(0.8)
_BARE_OK = {"type": "ConfigureSuccess"}

# Every ordering of an answer against its windows: within the first one, after
# it (the message is overdue: its answer keeps its place), after both (given
# up), each with nothing behind it or with the next message already sent, and
# for a success, a refusal, and a busy refusal. Each is (steps, the eot
# thresholds sent, patience afterwards); a number in the steps is how many
# messages have gone out by then.
_ORDERINGS = {
    "success in its window": (["A", _A_OK], [1.0], True),
    "refusal in its window": (["A", _REFUSED], [1.0], False),
    # Flux was working on an older message whose answer was taken for another's.
    "busy refusal, nothing older waited for": (["A", _BUSY, _BARE_OK, _A_OK], [1.0, 1.0], True),
    "busy refusal, nothing older waited for, its answer lost": (["A", _BUSY, "window", _A_OK], [1.0, 1.0], True),
    "late success, nothing behind": (["A", "window", "B", _A_OK, _B_OK], [1.0, 0.8], False),
    "late refusal, nothing behind": (["A", "window", "B", _REFUSED, _B_OK], [1.0, 0.8], False),
    "late success ahead of the next": (["A", "B", "window", _A_OK, _B_OK], [1.0, 0.8], False),
    "late refusal ahead of the next": (["A", "B", "window", _REFUSED, _B_OK], [1.0, 0.8], False),
    "the next one's success, the late answer lost": (["A", "B", "window", _B_OK], [1.0, 0.8], False),
    "busy refusal behind the late one": (["A", "B", "window", _BUSY, _A_OK, _B_OK], [1.0, 0.8, 0.8], False),
    "given-up success, nothing behind": (["A", "window", "window", _A_OK], [1.0], True),
    "given-up refusal, nothing behind": (["A", "window", "window", _REFUSED], [1.0], False),
    "given-up success ahead of the next": (["A", "window", "window", "B", _A_OK, _B_OK], [1.0, 0.8], False),
    "given-up refusal ahead of the next": (
        ["A", "window", "window", "B", _REFUSED, _B_OK, _B_OK],
        [1.0, 0.8, 0.8],
        False,
    ),
    "the next one's success, the given-up answer lost": (["A", "window", "window", "B", _B_OK], [1.0, 0.8], False),
    "the next one's refusal, the given-up answer lost": (
        ["A", "window", "window", "B", _REFUSED, "window", _B_OK],
        [1.0, 0.8, 0.8],
        False,
    ),
    # Flux is still working on the given-up one: the restore waits for its answer, not just the busy refusal.
    "busy refusal behind the given-up one": (
        ["A", "window", "window", "B", _BUSY, 2, _A_OK, _B_OK],
        [1.0, 0.8, 0.8],
        False,
    ),
    "busy refusals behind the given-up one, a window apart": (
        ["A", "window", "window", "B", _BUSY, 2, "window", _BUSY, 3, _A_OK, _B_OK],
        [1.0, 0.8, 0.8, 0.8],
        False,
    ),
}


class _FluxModel:
    """Flux as the adapter meets it.

    It processes one Configure at a time, refuses one that arrives while
    another is pending as busy at once, and sends its answers in the order it
    produced them. A keyterm with ``BAD`` in it is refused. A success reports
    the thresholds it left applied, or nothing (``bare``).
    """

    def __init__(self, *, bare: bool) -> None:
        self.bare = bare
        self.thresholds: dict[str, Any] = {"eot_threshold": 0.7, "eot_timeout_ms": 5000}
        self.keyterms: list[str] = []
        self.pending: dict[str, Any] | None = None
        # Answers not read yet, each with the Configure it answers.
        self.out: collections.deque[tuple[dict[str, Any], dict[str, Any]]] = collections.deque()
        self.busy = 0
        self._read = 0

    def take(self, ws: _FakeWs) -> None:
        """Read the Configures the adapter wrote since the last call."""
        while self._read < len(ws.sent):
            msg = json.loads(ws.sent[self._read])
            self._read += 1
            if msg.get("type") != "Configure":
                continue
            if self.pending is not None:
                self.out.append((_BUSY, msg))
                self.busy += 1
            else:
                self.pending = msg

    def process(self) -> bool:
        """Answer the pending Configure, if any."""
        if self.pending is None:
            return False
        msg, self.pending = self.pending, None
        if any("BAD" in term for term in msg.get("keyterms", [])):
            self.out.append((_REFUSED, msg))
            return True
        self.thresholds.update(msg.get("thresholds", {}))
        self.keyterms = msg.get("keyterms", self.keyterms)
        answer: dict[str, Any] = {"type": "ConfigureSuccess"}
        if not self.bare:
            answer["thresholds"] = dict(self.thresholds)
        self.out.append((answer, msg))
        return True


async def _explore(seed: int, mode: str, windows: _AnswerWindows) -> tuple[list[str], list[str]]:
    """One random run of the adapter against :class:`_FluxModel`: the invariants it broke, and its steps.

    ``mode`` names what may happen besides Flux answering each message in
    order: ``slow`` (an answer window runs out before Flux answers), ``late``
    (an answer is read later than Flux sent it), ``loss`` (an answer never
    arrives) and ``bare`` (successes report no config).
    """
    slow, late, loss, bare = (flag in mode.split(",") for flag in ("slow", "late", "loss", "bare"))
    rng = random.Random(f"{mode}:{seed}")
    stt = DeepgramFluxSTT()
    stt._ws = _FakeWs()
    stt._input_config = AudioInputConfig(model="flux-general-multi")
    model = _FluxModel(bare=bare)
    problems: list[str] = []
    trail: list[str] = []
    asked: dict[str, Any] = {}
    lost = 0
    ran_out = 0
    # Whether the adapter can know what Flux has applied: not while the answer
    # to a thresholds Configure was lost and no success reporting them came since.
    patience_known = True

    def check(where: str) -> None:
        expired = [entry.expired for entry in stt._configure_sent]
        if expired != sorted(expired, reverse=True) or deepgram._IN_FLIGHT in expired[:-1]:
            problems.append(f"{where}: sent messages out of order {expired}")
        if (stt._configure_timeout is not None) != any(e < deepgram._GIVEN_UP for e in expired):
            problems.append(f"{where}: timer {'on' if stt._configure_timeout else 'off'} with {expired}")
        # Only a window running out sends a message past one Flux may still be working on.
        if model.busy > ran_out:
            problems.append(f"{where}: {model.busy} busy refusals, {ran_out} windows ran out")

    async def window() -> bool:
        nonlocal ran_out
        if not await windows.run_out_if_open(stt):
            return False
        ran_out += 1
        return True

    async def deliver() -> None:
        nonlocal patience_known
        answer, _ = model.out.popleft()
        patience_known |= "thresholds" in answer
        await stt._handle_message(answer)
        model.take(stt._ws)

    async def quiet() -> None:
        """Flux answers everything; a window runs out only when nothing else can happen."""
        for _ in range(200):
            model.take(stt._ws)
            if model.out:
                await deliver()
            elif not model.process() and not await window():
                return
            check("quiet")
        problems.append("never quiet")

    def patience_wrong() -> str | None:
        if stt.patient_thresholds_live == (model.thresholds["eot_threshold"] >= 1.0):
            return None
        return f"patience {stt.patient_thresholds_live}, Flux at {model.thresholds['eot_threshold']}"

    async def fresh_refusal() -> None:
        """A fresh message Flux refuses is sent at most twice, and then nothing waits."""
        sent = len(stt._ws.sent)
        await stt.update_keyterms(["ZZBAD"])
        await quiet()
        copies = sum("ZZBAD" in line for line in stt._ws.sent[sent:])
        if copies > (2 if lost else 1):
            problems.append(f"a fresh refused message went out {copies} times")
        if stt._configure_waiting or stt._configure_timeout is not None:
            problems.append("a fresh refused message left something waiting")

    async def fresh_update() -> None:
        """A fresh thresholds update settles patience, whatever came before."""
        patient = not stt.patient_thresholds_live
        await stt.configure_turn(eot_threshold=1.0 if patient else 0.8, eot_timeout_ms=2000, patient=patient)
        await quiet()
        if wrong := patience_wrong():
            problems.append(f"after a fresh update: {wrong}")

    with capture_logs() as logs:
        for step in range(14):
            acts = ["A", "B", "K", "KBAD", "process", "process"]
            acts += ["deliver", "deliver"] if late else []
            acts += ["window"] if slow else []
            acts += ["lose"] if loss else []
            act = rng.choice(acts)
            trail.append(act)
            if act == "A":
                await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
                asked["thresholds"] = 1.0
            elif act == "B":
                await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
                asked["thresholds"] = 0.8
            elif act.startswith("K"):
                asked["keyterms"] = [f"T{rng.randrange(100)}{act[1:]}"]
                await stt.update_keyterms(asked["keyterms"])
            elif act == "process":
                model.process()
            elif act == "deliver" and model.out:
                await deliver()
            elif act == "lose" and (model.out if late else model.process()):
                _, msg = model.out.popleft() if late else model.out.pop()
                patience_known &= "thresholds" not in msg
                lost += 1
            elif act == "window":
                await window()
            model.take(stt._ws)
            while not late and model.out:
                await deliver()
            check(f"step {step} ({act})")
        await quiet()
        if stt._configure_waiting:
            problems.append(f"left queued: {sorted(stt._configure_waiting)}")
        if len(stt._configure_sent) > lost:
            problems.append(f"{len(stt._configure_sent)} sent messages unresolved, {lost} answers lost")
        # Successes that report nothing are told apart only by order.
        if patience_known and (not bare or not (lost or ran_out)) and (wrong := patience_wrong()):
            problems.append(wrong)
        dropped = {log["kind"] for log in logs if log["event"] == "dg_flux_configure_dropped"}
        if dropped and not slow:
            problems.append(f"dropped {sorted(dropped)} with no window run out")
        # Every update is applied, or dropped with a warning once Flux kept
        # refusing it as busy. Not when an answer can be read windows late:
        # then which message it answers is a guess.
        if not (slow and late):
            if "thresholds" in asked and "thresholds" not in dropped:
                if model.thresholds["eot_threshold"] != asked["thresholds"]:
                    problems.append("thresholds update never applied")
            keyterms = asked.get("keyterms", [])
            if keyterms and "BAD" not in keyterms[0] and "keyterms" not in dropped:
                if model.keyterms != keyterms:
                    problems.append("keyterms update never applied")
        # The first of these meets the given-up messages the run left behind
        # and settles them all, so each goes first in half the runs.
        fresh = [fresh_refusal, fresh_update]
        for check_fresh in fresh if seed % 2 else reversed(fresh):
            await check_fresh()
    stt._ws = None
    await stt.close()
    return problems, trail


_EXPLORED_MODES = [
    ",".join(flag for flag in flags if flag) or "plain"
    for flags in itertools.product(("", "late"), ("", "slow"), ("", "loss"), ("", "bare"))
]
_EXPLORED_SEEDS = 150


class TestFluxConfigureAnswers:
    """Flux answers each ``Configure`` once, in order, with no id: every answer is attributed exactly once."""

    @staticmethod
    async def _settled(stt: DeepgramFluxSTT) -> None:
        """Nothing is left waiting for an answer already received.

        A new Configure goes out at once, and its refusal is taken as its own:
        nothing is sent again and no answer window stays open.
        """
        sent = len(stt._ws.sent)
        assert await stt.update_keyterms(["Norte Market"])
        assert len(stt._ws.sent) == sent + 1, "a new Configure waits behind an answer already received"
        await stt._handle_message(_REFUSED)
        assert stt._configure_timeout is None, "its refusal was taken for an earlier message's"
        assert not stt._configure_waiting
        assert await stt.update_keyterms(["Timbal"])
        assert len(stt._ws.sent) == sent + 2

    @pytest.mark.parametrize("steps,sent,patient", list(_ORDERINGS.values()), ids=list(_ORDERINGS))
    async def test_every_answer_settles_exactly_one_message(self, flux, steps, sent, patient) -> None:
        stt, windows = flux
        for step in steps:
            if step == "A":
                assert await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
            elif step == "B":
                assert await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
            elif step == "window":
                await windows.run_out(stt)
            elif isinstance(step, int):
                assert len(stt._ws.sent) == step
            else:
                await stt._handle_message(step)
        assert [json.loads(raw)["thresholds"]["eot_threshold"] for raw in stt._ws.sent] == sent
        assert stt.patient_thresholds_live is patient
        await self._settled(stt)

    async def test_a_refusal_for_a_given_up_message_resends_the_next_one_after_its_window(self, flux) -> None:
        """The refusal may be the in-flight message's: its copy goes out after one more window, not at once."""
        stt, windows = flux
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await windows.run_out(stt)
        await windows.run_out(stt)
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        await stt._handle_message(_REFUSED)
        assert len(stt._ws.sent) == 2
        assert await stt.update_keyterms(["Norte Market"])  # waits behind the restore's own answer
        assert len(stt._ws.sent) == 2
        await windows.run_out(stt)
        assert [json.loads(raw) for raw in stt._ws.sent[2:]] == [
            {"type": "Configure", "thresholds": {"eot_threshold": 0.8, "eot_timeout_ms": 2000}}
        ]
        await stt._handle_message(_B_OK)
        assert json.loads(stt._ws.sent[-1]) == {"type": "Configure", "keyterms": ["Norte Market"]}

    async def test_a_bare_success_settles_patience_past_a_given_up_message(self, flux) -> None:
        """A message given up on is presumed lost: it does not stop a success reporting nothing from settling the next."""
        stt, windows = flux
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await stt._handle_message(_BARE_OK)
        assert stt.patient_thresholds_live is True
        await stt.update_keyterms(["Norte Market"])
        await windows.run_out(stt)
        await windows.run_out(stt)
        await stt.configure_turn(eot_threshold=0.8, eot_timeout_ms=2000, patient=False)
        assert len(stt._ws.sent) == 3
        await stt._handle_message(_BARE_OK)
        assert stt.patient_thresholds_live is False

    async def test_a_message_refused_behind_a_lost_answer_goes_out_twice_at_most(self, flux) -> None:
        """Its refusal is taken for the lost answer's; its copy's refusal is its own, and nothing is left waiting."""
        stt, windows = flux
        await stt.configure_turn(eot_threshold=1.0, eot_timeout_ms=2500, patient=True)
        await windows.run_out(stt)
        await windows.run_out(stt)
        sent = len(stt._ws.sent)
        await stt.update_keyterms(["Norte Market"])
        await stt._handle_message(_REFUSED)
        await windows.run_out(stt)
        await stt._handle_message(_REFUSED)
        assert [json.loads(raw) for raw in stt._ws.sent[sent:]] == [
            {"type": "Configure", "keyterms": ["Norte Market"]}
        ] * 2
        assert stt._configure_timeout is None
        assert not stt._configure_waiting
        await self._settled(stt)

    @pytest.mark.parametrize("mode", _EXPLORED_MODES)
    async def test_random_runs_keep_every_invariant(self, monkeypatch, mode) -> None:
        """Seeded random runs against a model of Flux (:func:`_explore`): the same runs every time."""
        windows = _AnswerWindows()
        monkeypatch.setattr(deepgram, "asyncio", windows)
        failures = []
        for seed in range(_EXPLORED_SEEDS):
            problems, trail = await _explore(seed, mode, windows)
            if problems:
                failures.append(f"seed {seed}: {problems[0]} after {trail}")
        assert not failures, f"{len(failures)} of {_EXPLORED_SEEDS} runs:\n" + "\n".join(failures[:5])


class TestProviderDisconnect:
    @pytest.mark.parametrize("requested", [False, True])
    async def test_normal_websocket_exhaustion_only_reports_unrequested_close(self, requested):
        class ClosedSocket:
            close_code = 1000

            async def __aiter__(self):
                return
                yield  # pragma: no cover

        stt = DeepgramFluxSTT()
        stt._ws = ClosedSocket()
        if requested:
            stt._stop.set()
        await stt._receive_loop()
        if requested:
            assert [event async for event in stt.events()] == []
        else:
            with pytest.raises(RuntimeError, match="STT connection closed unexpectedly"):
                await anext(stt.events())


class TestFluxUri:
    def _parse(self, stt: DeepgramFluxSTT, config: AudioInputConfig) -> dict:
        uri = stt._build_uri(config)
        parsed = urlparse(uri)
        assert parsed.scheme == "wss"
        assert parsed.path == "/v2/listen"
        return parse_qs(parsed.query)

    def test_defaults(self) -> None:
        q = self._parse(DeepgramFluxSTT(), AudioInputConfig())
        assert q["model"] == [DEFAULT_FLUX_MODEL]
        assert q["encoding"] == ["linear16"]
        assert q["sample_rate"] == ["16000"]
        assert q["eot_timeout_ms"] == ["2000"]
        assert "language" not in q

    def test_language_hint_only_for_multi(self) -> None:
        q = self._parse(DeepgramFluxSTT(), AudioInputConfig(language="es"))
        assert q["language_hint"] == ["es"]
        q = self._parse(DeepgramFluxSTT(), AudioInputConfig(model="flux-general-en", language="es"))
        assert "language_hint" not in q

    def test_foreign_model_replaced(self) -> None:
        # Only TIMBAL_STT_PROVIDER switched; env stt_model still Scribe's.
        q = self._parse(DeepgramFluxSTT(), AudioInputConfig(model="scribe_v2_realtime"))
        assert q["model"] == [DEFAULT_FLUX_MODEL]

    def test_extra_passthrough_filtered(self) -> None:
        config = AudioInputConfig(
            extra={
                "eot_threshold": 0.8,
                "eot_timeout_ms": 3000,
                "keyterm": ["Timbal", "Scribe"],
                # Scribe-only knob must not leak into the Flux query.
                "commit_strategy": "vad",
            }
        )
        q = self._parse(DeepgramFluxSTT(), config)
        assert q["eot_threshold"] == ["0.8"]
        assert q["eot_timeout_ms"] == ["3000"]
        assert q["keyterm"] == ["Timbal", "Scribe"]
        assert "commit_strategy" not in q


class TestNovaEventMapping:
    def _results(self, text: str, *, is_final: bool, speech_final: bool = False, **kw) -> dict:
        return {
            "type": "Results",
            "is_final": is_final,
            "speech_final": speech_final,
            "channel": {"alternatives": [{"transcript": text}]},
            **kw,
        }

    async def test_interim_is_partial(self) -> None:
        stt = DeepgramNovaSTT()
        await stt._handle_message(self._results("hello", is_final=False))
        events = _drain(stt)
        assert [(e.type, e.text) for e in events] == [("partial", "hello")]

    async def test_is_final_buffers_until_speech_final(self) -> None:
        """Deepgram's documented recipe: concat is_final segments, flush on speech_final."""
        stt = DeepgramNovaSTT()
        await stt._handle_message(self._results("yeah so my credit card number is two two", is_final=True))
        assert _drain(stt) == []
        await stt._handle_message(self._results("two two three three three three", is_final=True, speech_final=True))
        events = _drain(stt)
        assert [(e.type, e.text) for e in events] == [
            ("committed", "yeah so my credit card number is two two two two three three three three")
        ]
        assert stt._segments == []

    async def test_an_utterance_takes_the_language_of_its_longest_segment(self) -> None:
        """Nova-3 with ``language="multi"`` names a language per final segment (2026-11-28: a Catalan sentence came
        as «bon día» ``["es"]``, then the rest ``["ca"]``)."""
        stt = DeepgramNovaSTT()

        def segment(text: str, languages: list[str], **kw) -> dict:
            message = self._results(text, is_final=True, **kw)
            message["channel"]["alternatives"][0]["languages"] = languages
            return message

        await stt._handle_message(segment("bon día", ["es"]))
        await stt._handle_message(segment("truco perquè tinc una roda punxada", ["ca"], speech_final=True))
        await stt._handle_message(self._results("no language reported", is_final=True, speech_final=True))
        assert [(e.text, e.language) for e in _drain(stt)] == [
            ("bon día truco perquè tinc una roda punxada", "ca"),
            ("no language reported", None),
        ]

    async def test_partial_includes_buffered_segments(self) -> None:
        stt = DeepgramNovaSTT()
        await stt._handle_message(self._results("hello there", is_final=True))
        await stt._handle_message(self._results("how are", is_final=False))
        events = _drain(stt)
        assert [(e.type, e.text) for e in events] == [("partial", "hello there how are")]

    async def test_from_finalize_flushes(self) -> None:
        """commit() → Finalize → is_final response with from_finalize must commit."""
        stt = DeepgramNovaSTT()
        await stt._handle_message(self._results("stop the music", is_final=True, from_finalize=True))
        events = _drain(stt)
        assert [(e.type, e.text) for e in events] == [("committed", "stop the music")]

    async def test_utterance_end_flushes_buffer(self) -> None:
        stt = DeepgramNovaSTT()
        await stt._handle_message(self._results("hello there", is_final=True))
        await stt._handle_message({"type": "UtteranceEnd", "last_word_end": 1.2})
        events = _drain(stt)
        assert [(e.type, e.text) for e in events] == [("committed", "hello there")]

    async def test_empty_speech_final_no_commit(self) -> None:
        stt = DeepgramNovaSTT()
        await stt._handle_message(self._results("", is_final=True, speech_final=True))
        assert _drain(stt) == []

    async def test_error_surfaces(self) -> None:
        stt = DeepgramNovaSTT()
        await stt._handle_message({"type": "Error", "description": "NET-0001"})
        events = _drain(stt)
        assert events[0].type == "error"
        assert "NET-0001" in events[0].text

    async def test_commit_sends_finalize(self) -> None:
        stt = DeepgramNovaSTT()
        ws = _FakeWs()
        stt._ws = ws
        await stt.commit()
        assert [json.loads(m) for m in ws.sent if isinstance(m, str)] == [{"type": "Finalize"}]


class TestNovaUri:
    def _parse(self, config: AudioInputConfig) -> dict:
        uri = DeepgramNovaSTT()._build_uri(config)
        parsed = urlparse(uri)
        assert parsed.path == "/v1/listen"
        return parse_qs(parsed.query)

    def test_defaults(self) -> None:
        q = self._parse(AudioInputConfig())
        assert q["model"] == [DEFAULT_NOVA_MODEL]
        assert q["encoding"] == ["linear16"]
        assert q["interim_results"] == ["true"]
        assert q["smart_format"] == ["true"]
        assert q["punctuate"] == ["true"]
        assert q["endpointing"] == ["300"]
        assert q["channels"] == ["1"]

    def test_language_and_extra_override(self) -> None:
        q = self._parse(AudioInputConfig(language="es", extra={"endpointing": 500, "utterance_end_ms": 1000}))
        assert q["language"] == ["es"]
        assert q["endpointing"] == ["500"]
        assert q["utterance_end_ms"] == ["1000"]

    def test_foreign_model_replaced(self) -> None:
        q = self._parse(AudioInputConfig(model="scribe_v2_realtime"))
        assert q["model"] == [DEFAULT_NOVA_MODEL]
        q = self._parse(AudioInputConfig(model="flux-general-en"))
        assert q["model"] == [DEFAULT_NOVA_MODEL]

    def test_nova_variant_kept(self) -> None:
        q = self._parse(AudioInputConfig(model="nova-3-medical"))
        assert q["model"] == ["nova-3-medical"]


class TestResolveStt:
    def test_explicit_providers(self) -> None:
        assert isinstance(resolve_stt("elevenlabs"), ElevenLabsRealtimeSTT)
        assert isinstance(resolve_stt("deepgram"), DeepgramFluxSTT)
        assert isinstance(resolve_stt("deepgram", model="nova-3"), DeepgramNovaSTT)
        assert isinstance(resolve_stt("deepgram", model="flux-general-en"), DeepgramFluxSTT)
        # Leftover Scribe model + bare deepgram must NOT silently become Nova.
        assert isinstance(resolve_stt("deepgram", model="scribe_v2_realtime"), DeepgramFluxSTT)
        assert isinstance(resolve_stt("munsit"), MunsitStreamSTT)
        assert isinstance(resolve_stt("faseeh"), MunsitStreamSTT)
        # Label wins over a stale model id from env defaults.
        assert isinstance(resolve_stt("munsit", model="scribe_v2_realtime"), MunsitStreamSTT)

    def test_ui_labels(self) -> None:
        assert isinstance(resolve_stt("deepgram-flux"), DeepgramFluxSTT)
        assert isinstance(resolve_stt("deepgram-nova"), DeepgramNovaSTT)
        # Label wins over a stale model id from env defaults.
        assert isinstance(resolve_stt("deepgram-flux", model="scribe_v2_realtime"), DeepgramFluxSTT)
        assert isinstance(resolve_stt("deepgram-nova", model="flux-general-multi"), DeepgramNovaSTT)

    def test_inference_from_model(self) -> None:
        assert isinstance(resolve_stt(None, model="flux-general-multi"), DeepgramFluxSTT)
        assert isinstance(resolve_stt(None, model="nova-3"), DeepgramNovaSTT)
        assert isinstance(resolve_stt(None, model="munsit-en-ar"), MunsitStreamSTT)
        assert isinstance(resolve_stt(None, model="munsit"), MunsitStreamSTT)
        assert isinstance(resolve_stt(None, model="scribe_v2_realtime"), ElevenLabsRealtimeSTT)
        assert isinstance(resolve_stt(None, model=None), ElevenLabsRealtimeSTT)

    def test_effective_stt_model(self) -> None:
        assert effective_stt_model(DeepgramFluxSTT(), "scribe_v2_realtime") == DEFAULT_FLUX_MODEL
        assert effective_stt_model(DeepgramFluxSTT(), "flux-general-en") == "flux-general-en"
        assert effective_stt_model(DeepgramNovaSTT(), "scribe_v2_realtime") == DEFAULT_NOVA_MODEL
        assert effective_stt_model(DeepgramNovaSTT(), "nova-3-general") == "nova-3-general"
        assert effective_stt_model(DeepgramNovaSTT(), "munsit-en-ar") == DEFAULT_NOVA_MODEL
        assert effective_stt_model(MunsitStreamSTT(), "scribe_v2_realtime") == "munsit-en-ar"
        assert effective_stt_model(MunsitStreamSTT(), "flux-general-multi") == "munsit-en-ar"
        assert effective_stt_model(MunsitStreamSTT(), "munsit") == "munsit"
        # Unknown-provider fallback → ElevenLabs must not keep a foreign id.
        assert effective_stt_model(ElevenLabsRealtimeSTT(), "flux-general-multi") is None
        assert effective_stt_model(ElevenLabsRealtimeSTT(), "nova-3") is None
        assert effective_stt_model(ElevenLabsRealtimeSTT(), "munsit-en-ar") is None
        assert effective_stt_model(ElevenLabsRealtimeSTT(), "scribe_v2_realtime") == "scribe_v2_realtime"
        assert effective_stt_model(ElevenLabsRealtimeSTT(), None) is None

    def test_unknown_provider_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown STT provider"):
            resolve_stt("whisper-cpp")

    def test_stt_provider_id(self) -> None:
        assert stt_provider_id(DeepgramFluxSTT()) == "deepgram-flux"
        assert stt_provider_id(DeepgramNovaSTT()) == "deepgram-nova"
        assert stt_provider_id(MunsitStreamSTT()) == "munsit"
        assert stt_provider_id(ElevenLabsRealtimeSTT()) == "elevenlabs"

    def test_is_flux_model(self) -> None:
        assert is_flux_model("flux-general-multi")
        assert is_flux_model("FLUX-GENERAL-EN")
        assert not is_flux_model("nova-3")
        assert not is_flux_model(None)
        assert not is_flux_model("")
