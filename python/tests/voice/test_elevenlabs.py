"""ElevenLabs adapters: what actually goes on the wire."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from structlog.testing import capture_logs
from timbal.voice import elevenlabs as el
from timbal.voice.providers import AudioInputConfig, AudioOutputConfig, TranscriptEvent


class _IdleWs:
    """A socket that never yields and accepts sends — enough to let ``connect`` return."""

    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.closed = False

    def __aiter__(self) -> _IdleWs:
        return self

    async def __anext__(self) -> str:
        raise StopAsyncIteration

    async def send(self, data: Any) -> None:
        self.sent.append(data)

    async def close(self) -> None:
        self.closed = True


async def _connect_uri(monkeypatch: pytest.MonkeyPatch, config: AudioInputConfig) -> dict[str, list[str]]:
    seen: dict[str, str] = {}

    async def fake_connect(uri: str, **_kw: Any) -> _IdleWs:
        seen["uri"] = uri
        return _IdleWs()

    monkeypatch.setattr(el, "ws_connect", fake_connect)
    stt = el.ElevenLabsRealtimeSTT(api_key="test-key")
    await stt.connect(config)
    try:
        return parse_qs(urlsplit(seen["uri"]).query, keep_blank_values=True)
    finally:
        await stt.close()


class TestScribeRealtimeQuery:
    async def test_list_extras_become_repeated_params(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``keyterms`` is the one vocabulary-biasing knob Scribe has, and the
        API only reads it as ``keyterms=a&keyterms=b``. A stringified list
        (``keyterms=['a', 'b']``) silently biases towards one bogus term."""
        q = await _connect_uri(
            monkeypatch,
            AudioInputConfig(extra={"keyterms": ["Acme", "Timbal AI"], "secondary_languages": ["es", "fr"]}),
        )
        assert q["keyterms"] == ["Acme", "Timbal AI"]
        assert q["secondary_languages"] == ["es", "fr"]
        assert q["model_id"] == [el._DEFAULT_STT_MODEL]
        assert q["commit_strategy"] == ["vad"]

    async def test_scalars_and_booleans_are_wire_spelled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        q = await _connect_uri(
            monkeypatch,
            AudioInputConfig(
                language="en",
                extra={"vad_threshold": 0.4, "include_timestamps": True, "no_verbatim": False, "_private": "x"},
            ),
        )
        assert q["language_code"] == ["en"]
        assert q["vad_threshold"] == ["0.4"]
        assert q["include_timestamps"] == ["true"]
        assert q["no_verbatim"] == ["false"]
        assert "_private" not in q
        assert "stt_host" not in q

    async def test_scribe_v3_live_is_the_default_and_v2_stays_selectable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert (await _connect_uri(monkeypatch, AudioInputConfig()))["model_id"] == ["scribe_v3_live"]
        q = await _connect_uri(monkeypatch, AudioInputConfig(model="scribe_v2_realtime"))
        assert q["model_id"] == ["scribe_v2_realtime"]

    async def test_v3_live_options_reach_the_wire(self, monkeypatch: pytest.MonkeyPatch) -> None:
        q = await _connect_uri(
            monkeypatch,
            AudioInputConfig(extra={"commit_strategy": "turn_prediction", "diarize": True}),
        )
        assert q["commit_strategy"] == ["turn_prediction"]
        assert q["diarize"] == ["true"]

    async def test_keyterms_over_the_realtime_limits_are_dropped_not_sent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Realtime Scribe refuses the whole connection for a 51st term or a
        21-character one (v2 and v3 Live, checked against the API). A Flux
        agent with 100 phrases falls back here when Deepgram has no key."""
        terms = ["a phrase of twenty-five ch"] + [f"t{i}" for i in range(60)]
        q = await _connect_uri(monkeypatch, AudioInputConfig(keyterms=terms))
        assert q["keyterms"] == [f"t{i}" for i in range(50)]
        q = await _connect_uri(monkeypatch, AudioInputConfig(extra={"keyterms": terms}))
        assert q["keyterms"] == [f"t{i}" for i in range(50)]
        q = await _connect_uri(monkeypatch, AudioInputConfig(keyterms=["Norte Market", "exactly twenty chars"]))
        assert q["keyterms"] == ["Norte Market", "exactly twenty chars"]

    async def test_flux_language_list_becomes_secondary_languages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``stt_languages`` is a Flux setting, so a list only gets here on the
        fallback to Scribe. It used to raise, which failed every such call
        (unless the agent also had keyterms, which skipped the check)."""
        q = await _connect_uri(monkeypatch, AudioInputConfig(language="es-ES", languages=["es", "en", "en-US", "fr"]))
        assert q["language_code"] == ["es-ES"]
        assert q["secondary_languages"] == ["en", "fr"]
        q = await _connect_uri(
            monkeypatch,
            AudioInputConfig(languages=["es", "en"], keyterms=["Acme"], extra={"secondary_languages": ["ca"]}),
        )
        assert q["secondary_languages"] == ["ca"]
        assert "secondary_languages" not in await _connect_uri(
            monkeypatch, AudioInputConfig(language="es", languages=["es"])
        )


class _ScriptedWs(_IdleWs):
    """Replays server frames, then ends like a closed socket."""

    def __init__(self, frames: list[dict[str, Any]]) -> None:
        super().__init__()
        self._frames = [json.dumps(frame) for frame in frames]

    async def __anext__(self) -> str:
        if not self._frames:
            raise StopAsyncIteration
        return self._frames.pop(0)


async def _transcripts(monkeypatch: pytest.MonkeyPatch, frames: list[dict[str, Any]]) -> list[TranscriptEvent]:
    async def fake_connect(_uri: str, **_kw: Any) -> _ScriptedWs:
        return _ScriptedWs(frames)

    monkeypatch.setattr(el, "ws_connect", fake_connect)
    stt = el.ElevenLabsRealtimeSTT(api_key="test-key")
    await stt.connect(AudioInputConfig())
    try:
        return [event async for event in stt.events()]
    finally:
        await stt.close()


def _word(text: str, speaker: str | None, start: float, end: float, kind: str = "word") -> dict[str, Any]:
    return {"text": text, "start": start, "end": end, "type": kind, "speaker_id": speaker, "logprob": -0.4}


class TestScribeRealtimeMessages:
    """Frames below are the shapes ``scribe_v3_live`` and ``scribe_v2_realtime`` sent on 2026-11-10."""

    async def test_v3_live_turn_probability_rides_on_partials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        events = await _transcripts(
            monkeypatch,
            [
                {"message_type": "session_started", "session_id": "s", "config": {}},
                {"message_type": "partial_transcript", "text": "Hello", "turn_probability": 0.1},
                {"message_type": "partial_transcript", "text": "Hello there.", "turn_probability": 0.93},
                {"message_type": "partial_transcript", "text": "v2 has no score"},
                {"message_type": "committed_transcript", "text": "Hello there."},
            ],
        )
        assert [(e.type, e.text, e.confidence) for e in events] == [
            ("partial", "Hello", 0.1),
            ("partial", "Hello there.", 0.93),
            ("partial", "v2 has no score", None),
            ("committed", "Hello there.", None),
        ]

    async def test_timestamped_twin_does_not_commit_the_utterance_twice(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With ``include_timestamps`` both models send the plain commit and
        then the same words again with timestamps."""
        twin = {"message_type": "committed_transcript_with_timestamps", "text": "Yes.", "language_code": "en"}
        events = await _transcripts(
            monkeypatch,
            [
                {"message_type": "committed_transcript", "text": "Yes."},
                {**twin, "words": []},
                # The caller really does say it again: still its own commit.
                {"message_type": "committed_transcript", "text": "Yes."},
                {**twin, "words": []},
                # A timestamped commit with no plain one before it is kept.
                {**twin, "text": "Only timestamps.", "words": []},
            ],
        )
        assert [(e.type, e.text, e.language) for e in events] == [
            ("committed", "Yes.", None),
            # The language named after the commit: its own event, never a second commit.
            ("language", "Yes.", "en"),
            ("committed", "Yes.", None),
            ("language", "Yes.", "en"),
            ("committed", "Only timestamps.", "en"),
        ]

    async def test_language_detection_sends_the_timestamped_commit_first(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``include_language_detection`` alone, as ``scribe_v2_realtime`` sent it on 2026-11-28: the timestamped
        message first, with ``language_code``, then the plain commit with the same words. One commit."""
        timed = {"message_type": "committed_transcript_with_timestamps", "language_code": "es", "words": []}
        events = await _transcripts(
            monkeypatch,
            [
                {**timed, "text": "Hola, buenos días."},
                {"message_type": "committed_transcript", "text": "Hola, buenos días."},
                # Said again: a commit of its own.
                {**timed, "text": "Hola, buenos días."},
                {"message_type": "committed_transcript", "text": "Hola, buenos días."},
                # New speech in between: the plain commit is not the twin of the one before.
                {**timed, "text": "Sí."},
                {"message_type": "partial_transcript", "text": "Sí"},
                {"message_type": "committed_transcript", "text": "Sí."},
            ],
        )
        assert [(e.type, e.text, e.language) for e in events if e.type != "partial"] == [
            ("committed", "Hola, buenos días.", "es"),
            ("committed", "Hola, buenos días.", "es"),
            ("committed", "Sí.", "es"),
            ("committed", "Sí.", None),
        ]

    async def test_diarized_transcript_is_grouped_by_speaker_and_is_not_a_commit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events = await _transcripts(
            monkeypatch,
            [
                {"message_type": "committed_transcript", "text": "Change it. Sure, where to?", "segment_index": 0},
                {
                    "message_type": "diarized_transcript",
                    "segment_index": 0,
                    "text": "Change it. Sure, where to?",
                    "words": [
                        _word("Change", "speaker_0", 0.1, 0.4),
                        _word(" ", "speaker_0", 0.4, 0.5, "spacing"),
                        _word("it.", "speaker_0", 0.5, 0.7),
                        _word(" ", "speaker_1", 0.7, 1.4, "spacing"),
                        _word("Sure,", "speaker_1", 1.4, 1.7),
                        _word(" ", None, 1.7, 1.8, "spacing"),
                        _word("where", "speaker_1", 1.8, 2.0),
                        _word(" ", "speaker_1", 2.0, 2.1, "spacing"),
                        _word("to?", "speaker_1", 2.1, 2.4),
                    ],
                },
            ],
        )
        assert [e.type for e in events] == ["committed", "diarized"]
        assert events[0].speakers is None
        assert [(s.speaker_id, s.text, s.start, s.end) for s in events[1].speakers or []] == [
            ("speaker_0", "Change it.", 0.1, 0.7),
            ("speaker_1", "Sure, where to?", 1.4, 2.4),
        ]

    async def test_a_refused_query_surfaces_the_reason_elevenlabs_gave(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``invalid_request`` is followed by a 1008 close. It used to reach
        the session as a bare "connection closed"."""
        reason = "commit_strategy 'turn_prediction' is not supported by model_id 'scribe_v2_realtime'"
        with pytest.raises(RuntimeError, match="invalid_request.*turn_prediction.*scribe_v2_realtime"):
            await _transcripts(monkeypatch, [{"message_type": "invalid_request", "error": reason}])

    async def test_commit_throttled_is_fatal_and_keeps_its_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Two commits within 0.3s of audio: Scribe closes the session."""
        reason = "Session closed: only 0.00s of uncommitted audio. You need at least 0.3s of uncommitted audio."
        with pytest.raises(RuntimeError, match="commit_throttled.*uncommitted audio"):
            await _transcripts(monkeypatch, [{"message_type": "commit_throttled", "error": reason}])


def _partial(text: str, probability: float) -> dict[str, Any]:
    return {"message_type": "partial_transcript", "text": text, "turn_probability": probability}


async def _commits_sent(
    monkeypatch: pytest.MonkeyPatch, frames: list[dict[str, Any]], extra: dict[str, Any]
) -> tuple[int, el.ElevenLabsRealtimeSTT]:
    """How many ``commit: true`` frames the adapter sent while replaying `frames`."""
    ws = _ScriptedWs(frames)

    async def fake_connect(_uri: str, **_kw: Any) -> _ScriptedWs:
        return ws

    monkeypatch.setattr(el, "ws_connect", fake_connect)
    stt = el.ElevenLabsRealtimeSTT(api_key="test-key")
    await stt.connect(AudioInputConfig(extra=extra))
    async for _ in stt.events():
        pass
    return sum(json.loads(frame)["commit"] for frame in ws.sent), stt


class TestScribeCommitGap:
    """Scribe closes the session on a commit with under 0.3s of uncommitted audio."""

    async def test_a_commit_right_after_scribes_own_is_not_sent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The session's endpointer and Scribe (VAD silence, or turn
        prediction) can reach the same boundary together. In the replay
        harness that ended 4 of 78 calls at a 3s ceiling."""
        _, stt = await _commits_sent(monkeypatch, [{"message_type": "committed_transcript", "text": "Yes."}], {})
        await stt.commit()
        assert [json.loads(frame)["commit"] for frame in stt._ws.sent] == []

    async def test_back_to_back_commits_send_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, stt = await _commits_sent(monkeypatch, [], {})
        await stt.commit()
        await stt.commit()
        assert sum(json.loads(frame)["commit"] for frame in stt._ws.sent) == 1

    async def test_a_later_commit_is_sent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, stt = await _commits_sent(monkeypatch, [{"message_type": "committed_transcript", "text": "Yes."}], {})
        stt._committed_at -= 2.0  # two seconds of audio since
        await stt.commit()
        assert sum(json.loads(frame)["commit"] for frame in stt._ws.sent) == 1


class TestScribeTurnCommitThreshold:
    """``turn_commit_threshold``: commit from Scribe v3 Live's own turn probability."""

    async def test_it_is_ours_and_never_reaches_the_wire(self, monkeypatch: pytest.MonkeyPatch) -> None:
        q = await _connect_uri(
            monkeypatch, AudioInputConfig(extra={"turn_commit_threshold": 0.75, "turn_commit_partials": 2})
        )
        assert "turn_commit_threshold" not in q
        assert "turn_commit_partials" not in q
        assert q["commit_strategy"] == ["vad"]

    async def test_it_stands_down_under_turn_prediction(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Scribe commits on the same score. The two commits collide and
        Scribe closes the session with ``commit_throttled`` (seen live).
        ``VoiceConfig`` refuses the pair; a hello can still produce it."""
        extra = {"commit_strategy": "turn_prediction", "turn_commit_threshold": 0.75}
        sent, stt = await _commits_sent(monkeypatch, [_partial("Yes.", 0.80), _partial("Yes.", 0.85)], extra)
        assert sent == 0
        assert stt._turn_commit_threshold is None

    async def test_on_at_075_for_v3_live_under_vad_and_nowhere_else(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def sent(config: AudioInputConfig, probability: float) -> int:
            ws = _ScriptedWs([_partial("Yes.", probability)])

            async def fake_connect(_uri: str, **_kw: Any) -> _ScriptedWs:
                return ws

            monkeypatch.setattr(el, "ws_connect", fake_connect)
            stt = el.ElevenLabsRealtimeSTT(api_key="test-key")
            await stt.connect(config)
            async for _ in stt.events():
                pass
            return sum(json.loads(frame)["commit"] for frame in ws.sent)

        assert el.DEFAULT_TURN_COMMIT_THRESHOLD == 0.75
        assert await sent(AudioInputConfig(), 0.75) == 1
        assert await sent(AudioInputConfig(), 0.74) == 0
        assert await sent(AudioInputConfig(model="scribe_v3_live", extra={"commit_strategy": "vad"}), 0.8) == 1
        # v2 sends no score. If it ever did, the default is still v3 Live's.
        assert await sent(AudioInputConfig(model="scribe_v2_realtime"), 0.99) == 0
        # A manual caller owns every commit. Scribe's own prediction would collide.
        assert await sent(AudioInputConfig(extra={"commit_strategy": "manual"}), 0.99) == 0
        assert await sent(AudioInputConfig(extra={"commit_strategy": "turn_prediction"}), 0.99) == 0
        for off in (None, 0, 0.0):
            assert await sent(AudioInputConfig(extra={"turn_commit_threshold": off}), 0.99) == 0
        # Set explicitly, it works on manual too.
        manual = AudioInputConfig(extra={"commit_strategy": "manual", "turn_commit_threshold": 0.9})
        assert await sent(manual, 0.95) == 1

    async def test_one_commit_per_utterance_once_the_score_is_reached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        frames = [
            _partial("Yes, that", 0.02),
            _partial("Yes, that works.", 0.60),
            _partial("Yes, that works.", 0.79),
            _partial("Yes, that works.", 0.86),  # already asked: no second commit
            {"message_type": "committed_transcript", "text": "Yes, that works."},
        ]
        sent, _ = await _commits_sent(monkeypatch, frames, {"turn_commit_threshold": 0.75})
        assert sent == 1

    async def test_a_lone_spike_does_not_commit_when_two_partials_are_asked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A sentence boundary mid-speech scores high for one partial, then the caller goes on."""
        extra = {"turn_commit_threshold": 0.75, "turn_commit_partials": 2}
        spike = [_partial("Hello.", 0.80), _partial("Hello. This is", 0.01), _partial("Hello. This is a test.", 0.80)]
        assert (await _commits_sent(monkeypatch, spike, extra))[0] == 0
        held = [*spike, _partial("Hello. This is a test.", 0.85)]
        assert (await _commits_sent(monkeypatch, held, extra))[0] == 1

    async def test_the_sessions_own_commit_is_not_doubled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The endpointer and the probability rule asking for the same commit would be throttled."""
        _, stt = await _commits_sent(monkeypatch, [], {"turn_commit_threshold": 0.75})
        ws = stt._ws
        await stt.commit()
        await stt._maybe_commit_on_turn_probability("Yes.", 0.95)
        await stt.commit()
        assert sum(json.loads(frame)["commit"] for frame in ws.sent) == 1


class _Clock:
    """``time`` for the Scribe adapter: ``monotonic`` moves only when a test moves it."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def monotonic(self) -> float:
        return self.now


class _LiveScribeWs(_IdleWs):
    """Hands server frames to the adapter one at a time, when the test says."""

    def __init__(self) -> None:
        super().__init__()
        self._frames: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._given = 0
        self._asked = 0

    async def __anext__(self) -> str:
        self._asked += 1
        frame = await self._frames.get()
        if frame is None:
            raise StopAsyncIteration
        return json.dumps(frame)

    async def deliver(self, frame: dict[str, Any]) -> None:
        """One server frame. Returns once the adapter has handled it and asked for the next."""
        self._given += 1
        self._frames.put_nowait(frame)

        async def handled() -> None:
            while self._asked <= self._given:
                await asyncio.sleep(0)

        await asyncio.wait_for(handled(), timeout=30)

    def commits(self) -> int:
        return sum(json.loads(frame)["commit"] for frame in self.sent)

    async def close(self) -> None:
        self.closed = True
        self._frames.put_nowait(None)


@pytest.fixture
async def scribe(monkeypatch: pytest.MonkeyPatch):
    """Scribe v3 Live under ``vad``: the probability rule is on at 0.75, the silence ceiling is 1.5 s."""
    clock, ws = _Clock(), _LiveScribeWs()

    async def fake_connect(_uri: str, **_kw: Any) -> _LiveScribeWs:
        return ws

    monkeypatch.setattr(el, "time", clock)
    monkeypatch.setattr(el, "ws_connect", fake_connect)
    stt = el.ElevenLabsRealtimeSTT(api_key="test-key")
    await stt.connect(AudioInputConfig())
    yield ws, clock
    await stt.close()


_SCRIBE_COMMITS = {
    "plain": {"message_type": "committed_transcript", "text": "Yes."},
    "timestamped": {"message_type": "committed_transcript_with_timestamps", "text": "Yes.", "words": []},
}


class TestScribeTurnCommitAfterACommit:
    """What the probability rule does with the words after a Scribe commit."""

    @pytest.mark.parametrize("commit", list(_SCRIBE_COMMITS.values()), ids=list(_SCRIBE_COMMITS))
    async def test_a_replayed_tail_does_not_commit_the_next_utterance(self, scribe, commit) -> None:
        ws, clock = scribe
        await ws.deliver({**commit, "text": "Eso es todo. Adiós."})
        clock.now += 1.15
        # On the live websocket this requested a commit in the middle of "Espera, una cosa más".
        await ws.deliver(_partial("Adiós.", 0.83))
        assert ws.commits() == 0
        clock.now += 0.18
        await ws.deliver(_partial("Espera.", 0.1))
        clock.now += 0.7
        await ws.deliver(_partial("Espera, una cosa más.", 0.82))
        assert ws.commits() == 1

    async def test_a_real_repeat_of_the_last_word_can_still_commit(self, scribe) -> None:
        ws, clock = scribe
        await ws.deliver({"message_type": "committed_transcript", "text": "I said yes."})
        clock.now += 1.5
        await ws.deliver(_partial("Yes!", 0.91))
        assert ws.commits() == 0
        clock.now += 0.2
        await ws.deliver(_partial("Yes!", 0.94))
        assert ws.commits() == 1

    async def test_an_empty_reply_does_not_replace_the_last_spoken_words(self, scribe) -> None:
        ws, clock = scribe
        await ws.deliver({"message_type": "committed_transcript", "text": "Eso es todo. Adiós."})
        await ws.deliver({"message_type": "committed_transcript_with_timestamps", "text": "Eso es todo. Adiós."})
        await ws.deliver({"message_type": "committed_transcript", "text": ""})
        clock.now += 1.25
        await ws.deliver(_partial("ADiÓS", 0.91))
        assert ws.commits() == 0

    async def test_the_tail_must_start_on_a_word_boundary(self, scribe) -> None:
        ws, clock = scribe
        await ws.deliver({"message_type": "committed_transcript", "text": "Play the piano."})
        clock.now += 1.5
        await ws.deliver(_partial("No.", 0.91))
        assert ws.commits() == 1

    async def test_a_low_score_resets_confirmation_of_a_replayed_phrase(self, scribe) -> None:
        ws, clock = scribe
        await ws.deliver({"message_type": "committed_transcript", "text": "D'acord, fins demà."})
        clock.now += 1.25
        for score in (0.9, 0.2, 0.8):
            await ws.deliver(_partial("Fins demà!", score))
        assert ws.commits() == 0
        await ws.deliver(_partial("Fins demà!", 0.8))
        assert ws.commits() == 1

    async def test_manual_commit_strategy_has_no_vad_backstop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        extra = {"commit_strategy": "manual", "turn_commit_threshold": 0.75}
        frames = [{"message_type": "committed_transcript", "text": "I said yes."}]
        _, stt = await asyncio.wait_for(_commits_sent(monkeypatch, frames, extra), timeout=5)
        stt._committed_at -= 2.0
        await asyncio.wait_for(stt._maybe_commit_on_turn_probability("Yes.", 0.9), timeout=5)
        assert sum(json.loads(frame)["commit"] for frame in stt._ws.sent) == 1

    @pytest.mark.parametrize("commit", list(_SCRIBE_COMMITS.values()), ids=list(_SCRIBE_COMMITS))
    async def test_the_same_words_again_are_new_speech(self, scribe, commit) -> None:
        """A caller answering "Yes." twice: the second is not words stable since the first."""
        ws, clock = scribe
        await ws.deliver(_partial("Yes.", 0.2))
        clock.now += 2.0
        await ws.deliver(commit)
        clock.now += 1.5
        await ws.deliver(_partial("Yes.", 0.9))
        assert ws.commits() == 1

    async def test_words_stable_for_the_silence_ceiling_are_left_to_scribe(self, scribe) -> None:
        ws, clock = scribe
        await ws.deliver(_partial("Yes.", 0.2))
        clock.now += 1.2
        await ws.deliver(_partial("Yes.", 0.9))
        assert ws.commits() == 0

    async def test_a_commit_held_back_after_scribes_own_is_asked_for_again(self, scribe) -> None:
        """Too close to Scribe's commit, the commit is not sent, and the next partial asks again."""
        ws, clock = scribe
        await ws.deliver(_SCRIBE_COMMITS["plain"])
        clock.now += 0.5
        await ws.deliver(_partial("No.", 0.9))
        assert ws.commits() == 0
        clock.now += 0.6
        await ws.deliver(_partial("No.", 0.92))
        assert ws.commits() == 1
        clock.now += 1.1
        await ws.deliver(_partial("No.", 0.95))  # sent: Scribe's commit is awaited, not doubled
        assert ws.commits() == 1


class _TTSWs:
    """Queue server frames explicitly so audio ordering/errors are exercised."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.incoming: asyncio.Queue[dict | None] = asyncio.Queue()
        self.closed = False
        self.close_started = asyncio.Event()
        self.allow_close = asyncio.Event()
        self.allow_close.set()

    def __aiter__(self):
        return self

    async def __anext__(self):
        msg = await self.incoming.get()
        if msg is None:
            raise StopAsyncIteration
        return json.dumps(msg)

    async def send(self, raw):
        msg = json.loads(raw)
        if msg.get("close_context"):
            self.close_started.set()
            await self.allow_close.wait()
        self.sent.append(msg)

    async def close(self):
        self.closed = True
        self.incoming.put_nowait(None)


@pytest.fixture
async def tts_factory(monkeypatch):
    providers = []

    async def make(model="eleven_v4_turbo", **extra):
        ws = _TTSWs()
        seen = {}

        async def connect(uri, **kwargs):
            seen.update(uri=uri, **kwargs)
            return ws

        monkeypatch.setattr(el, "ws_connect", connect)
        p = el.ElevenLabsStreamTTS(api_key="test-key")
        providers.append(p)
        await p.connect(AudioOutputConfig(model=model, voice="test-voice", extra=extra))
        await p._preconnect_task
        return p, ws, seen

    yield make
    for p in providers:
        await p.close()


async def _collect(stream):
    async with asyncio.timeout(2):
        return b"".join([chunk async for chunk in stream.audio()])


@pytest.mark.parametrize("model", ["eleven_v4", "eleven_v4_turbo", "eleven_v3_conversational"])
async def test_dialogue_stream_registers_once_and_routes_audio(tts_factory, model):
    p, ws, seen = await tts_factory(model, auto_mode=True, inactivity_timeout=180)
    uri = urlsplit(seen["uri"])
    assert uri.path == "/v1/text-to-dialogue/multi-stream-input"
    assert parse_qs(uri.query) == {
        "model_id": [model],
        "output_format": ["pcm_16000"],
        "apply_text_normalization": ["on"],
    }
    assert seen["additional_headers"] == {"xi-api-key": "test-key"}
    stream = p.open_stream()
    await stream.feed("Hello ")
    await stream.feed("world.")
    await stream.end()
    assert ws.sent == [
        {"context_id": "ctx_1", "voices": ["test-voice"]},
        {"context_id": "ctx_1", "inputs": [{"text": "Hello ", "voice_id": "test-voice"}]},
        {"context_id": "ctx_1", "inputs": [{"text": "world.", "voice_id": "test-voice"}], "flush": True},
        {"context_id": "ctx_1", "close_context": True},
    ]
    ws.incoming.put_nowait({"context_id": "ctx_1", "audio": base64.b64encode(b"\x01\x02").decode()})
    ws.incoming.put_nowait({"context_id": "ctx_1", "is_final_audio_for_turn": True})
    ws.incoming.put_nowait({"context_id": "ctx_1", "audio": base64.b64encode(b"\x03\x04").decode()})
    ws.incoming.put_nowait({"context_id": "ctx_1", "is_final": True})
    assert await _collect(stream) == b"\x01\x02\x03\x04"
    assert not p._audio_queues


async def test_dialogue_flushes_each_finished_clause(tts_factory):
    """The dialogue endpoint has no ``auto_mode``: an unflushed "Done." waited for
    the next sentence, holding a reply's first audio for as long as the model paused."""
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    for text in (
        "Done. ",
        "I sent it",
        " to you: ",
        "the report",
        "\n",
        "First item\n",
        "Second item \n ",
        "¿Algo más?",
    ):
        await stream.feed(text)
    await stream.end()
    fed = [(m["inputs"][0]["text"], m.get("flush", False)) for m in ws.sent if "inputs" in m]
    assert fed == [
        ("Done. ", True),
        ("I sent it", False),
        (" to you: ", True),
        ("the report", False),
        ("First item\n", True),
        ("Second item \n ", True),
        ("¿Algo más?", True),
    ]


@pytest.mark.parametrize("model", ["eleven_flash_v2_5", "eleven_turbo_v2_5", "eleven_multilingual_v2"])
async def test_legacy_tts_keeps_original_protocol(tts_factory, model):
    p, ws, seen = await tts_factory(model)
    uri = urlsplit(seen["uri"])
    assert uri.path == "/v1/text-to-speech/test-voice/multi-stream-input"
    assert parse_qs(uri.query)["auto_mode"] == ["true"]
    assert parse_qs(uri.query)["inactivity_timeout"] == ["180"]
    stream = p.open_stream()
    await stream.feed("Hello.")
    await stream.end()
    await p._send_keepalive()
    assert ws.sent == [
        {"context_id": "ctx_1", "text": "Hello."},
        {"context_id": "ctx_1", "text": " ", "flush": True},
        {"context_id": "ctx_1", "close_context": True},
        {"context_id": "_ka", "text": ""},
    ]
    ws.incoming.put_nowait({"contextId": "ctx_1", "audio": base64.b64encode(b"\x01\x02").decode()})
    ws.incoming.put_nowait({"contextId": "ctx_1", "isFinal": True})
    assert await _collect(stream) == b"\x01\x02"


async def test_dialogue_synthesize_and_concurrent_stream_do_not_mix_audio(tts_factory):
    p, ws, _ = await tts_factory()
    greeting = p.synthesize("Welcome.")
    first = asyncio.create_task(anext(greeting))
    await asyncio.wait_for(ws.close_started.wait(), timeout=2)
    stream = p.open_stream()
    await stream.feed("Answer.")
    await stream.end()
    for ctx, audio in [("ctx_2", b"\x03\x04"), ("ctx_1", b"\x01\x02")]:
        ws.incoming.put_nowait({"context_id": ctx, "audio": base64.b64encode(audio).decode()})
        ws.incoming.put_nowait({"context_id": ctx, "is_final": True})
    assert await asyncio.wait_for(first, timeout=2) == b"\x01\x02"
    assert await _collect(stream) == b"\x03\x04"
    assert [chunk async for chunk in greeting] == []
    assert ws.sent[1] == {
        "context_id": "ctx_1",
        "inputs": [{"text": "Welcome. ", "voice_id": "test-voice"}],
        "flush": True,
    }


async def test_abort_drops_queued_audio_and_does_not_close_context_twice(tts_factory):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    await stream.feed("Interrupt me.")
    await stream.end()
    stream._queue.put_nowait({"audio": base64.b64encode(b"\x01\x02").decode()})
    await stream.abort()
    await stream.abort()
    await p._send_keepalive()
    assert await _collect(stream) == b""
    assert sum(bool(msg.get("close_context")) for msg in ws.sent) == 1
    assert not any(msg.get("keep_alive") for msg in ws.sent)


async def test_keepalive_only_targets_open_registered_contexts(tts_factory):
    p, ws, _ = await tts_factory()
    await p._send_keepalive()
    assert not ws.sent
    first, second = p.open_stream(), p.open_stream()
    await first.feed("One.")
    await second.feed("Two.")
    await first.abort()
    await p._send_keepalive()
    assert [msg for msg in ws.sent if msg.get("keep_alive")] == [{"context_id": "ctx_2", "keep_alive": True}]
    await second.abort()


async def test_keepalive_cannot_race_context_close(tts_factory):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    await stream.feed("One.")
    ws.allow_close.clear()
    closing = asyncio.create_task(stream.end())
    await asyncio.wait_for(ws.close_started.wait(), timeout=2)
    keepalive = asyncio.create_task(p._send_keepalive())
    ws.allow_close.set()
    await asyncio.wait_for(asyncio.gather(closing, keepalive), timeout=2)
    assert ws.sent[-1] == {"context_id": "ctx_1", "close_context": True}
    assert not any(msg.get("keep_alive") for msg in ws.sent)


async def test_dialogue_keepalive_interval_is_below_server_timeout(tts_factory, monkeypatch):
    intervals = []

    async def keepalive(self, interval):
        intervals.append(interval)
        await self._stop.wait()

    monkeypatch.setattr(el.ElevenLabsStreamTTS, "_keepalive_loop", keepalive)
    await tts_factory(tts_keepalive_interval=55)
    await asyncio.sleep(0)
    assert intervals == [10.0]


@pytest.mark.parametrize("partial_audio", [False, True])
async def test_unscoped_server_error_fails_all_streams_even_after_audio(tts_factory, partial_audio):
    p, ws, _ = await tts_factory()
    streams = [p.open_stream(), p.open_stream()]
    for stream in streams:
        await stream.feed("Hello.")
    if partial_audio:
        ws.incoming.put_nowait({"context_id": "ctx_1", "audio": base64.b64encode(b"\x01\x02").decode()})
    ws.incoming.put_nowait({"error": "context_limit_exceeded"})
    for stream in streams:
        with pytest.raises(RuntimeError, match="context_limit_exceeded"):
            await _collect(stream)


@pytest.mark.parametrize("operation", ["feed", "end"])
async def test_abort_prevents_pending_text_from_reopening_context(tts_factory, monkeypatch, operation):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    await stream.feed("First sentence")  # leave buffered text for end() to flush
    entered, resume = asyncio.Event(), asyncio.Event()
    original_send = p._send_text

    async def delayed_send(*args, **kwargs):
        entered.set()
        await resume.wait()
        await original_send(*args, **kwargs)

    monkeypatch.setattr(p, "_send_text", delayed_send)
    pending = asyncio.create_task(stream.feed("Too late.") if operation == "feed" else stream.end())
    await asyncio.wait_for(entered.wait(), timeout=2)
    await stream.abort()
    sent_at_abort = list(ws.sent)
    resume.set()
    await asyncio.wait_for(pending, timeout=2)
    await p._send_keepalive()
    assert ws.sent == sent_at_abort
    assert not p._dialogue_contexts
    assert not p._active_contexts
    assert await _collect(stream) == b""


@pytest.mark.parametrize("operation", ["abort", "end"])
async def test_stream_closed_during_connect_cannot_allocate_context(tts_factory, monkeypatch, operation):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    entered, resume = asyncio.Event(), asyncio.Event()
    original_ensure = p._ensure_ws

    async def delayed_ensure():
        entered.set()
        await resume.wait()
        await original_ensure()

    monkeypatch.setattr(p, "_ensure_ws", delayed_ensure)
    pending = asyncio.create_task(stream.feed("Too late."))
    await asyncio.wait_for(entered.wait(), timeout=2)
    await getattr(stream, operation)()
    resume.set()
    await asyncio.wait_for(pending, timeout=2)
    await p._send_keepalive()
    assert ws.sent == []
    assert not p._audio_queues
    assert not p._active_contexts
    assert not p._dialogue_contexts
    assert await _collect(stream) == b""


@pytest.mark.parametrize("model,final_key", [("eleven_v4_turbo", "is_final"), ("eleven_flash_v2_5", "isFinal")])
@pytest.mark.parametrize("completed", [True, False])
async def test_synthesis_error_depends_on_its_final_frame(tts_factory, model, final_key, completed):
    p, ws, _ = await tts_factory(model)
    speech = p.synthesize("Welcome.")
    first = asyncio.create_task(anext(speech))
    await asyncio.wait_for(ws.close_started.wait(), timeout=2)
    context_key = "context_id" if model == "eleven_v4_turbo" else "contextId"
    ws.incoming.put_nowait({context_key: "ctx_1", "audio": base64.b64encode(b"\x01\x02").decode()})
    if completed:
        ws.incoming.put_nowait({context_key: "ctx_1", final_key: True})
    # Reader observes a connection error before the consumer drains its queue.
    ws.incoming.put_nowait({"error": "connection_failed"})
    await asyncio.wait_for(p._reader_task, timeout=2)
    assert await asyncio.wait_for(first, timeout=2) == b"\x01\x02"
    if completed:
        assert [chunk async for chunk in speech] == []
    else:
        with pytest.raises(RuntimeError, match="connection_failed"):
            await anext(speech)


async def test_provider_close_while_dialogue_registration_finishes(tts_factory, monkeypatch):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    registering, closing, resume = asyncio.Event(), asyncio.Event(), asyncio.Event()
    send, teardown = ws.send, p._teardown_ws

    async def register(raw):
        await send(raw)
        if "voices" in json.loads(raw):
            registering.set()
            await closing.wait()

    async def delay_teardown():
        closing.set()
        await resume.wait()
        await teardown()

    monkeypatch.setattr(ws, "send", register)
    monkeypatch.setattr(p, "_teardown_ws", delay_teardown)
    feed = asyncio.create_task(stream.feed("Too late."))
    await asyncio.wait_for(registering.wait(), 2)
    close = asyncio.create_task(p.close())
    try:
        await asyncio.wait_for(feed, 2)
    finally:
        resume.set()
        await asyncio.wait_for(close, 2)
    assert ws.closed and not p._dialogue_contexts
    assert ws.sent == [{"context_id": "ctx_1", "voices": ["test-voice"]}]
    assert await _collect(stream) == b""


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("stage", ["queued", "connecting"])
async def test_provider_close_during_connection_cannot_reopen_socket(tts_factory, monkeypatch, streaming, stage):
    p, old, _ = await tts_factory()
    await p._teardown_ws()
    assert old.closed
    ws = _TTSWs()
    entered, resume = asyncio.Event(), asyncio.Event()
    ensure = p._ensure_ws

    async def delayed_ensure():
        if stage == "queued":
            entered.set()
            await resume.wait()
        return await ensure()

    async def connect(*_args, **_kwargs):
        entered.set()
        await resume.wait()
        return ws

    monkeypatch.setattr(p, "_ensure_ws", delayed_ensure)
    monkeypatch.setattr(el, "ws_connect", connect)
    stream = p.open_stream()

    async def speak():
        if streaming:
            await stream.feed("Too late.")
            return await _collect(stream)
        return b"".join([chunk async for chunk in p.synthesize("Too late.")])

    speaking = asyncio.create_task(speak())
    await asyncio.wait_for(entered.wait(), 2)
    await asyncio.wait_for(p.close(), 2)
    resume.set()
    assert await asyncio.wait_for(speaking, 2) == b""
    assert not ws.sent and (stage == "queued" or ws.closed)
    assert p._ws is None and not p._audio_queues and not p._active_contexts


async def test_late_handshake_cannot_replace_reconnected_socket(tts_factory, monkeypatch):
    p, _, _ = await tts_factory()
    cfg = p._out
    await p._teardown_ws()
    stale, current = _TTSWs(), _TTSWs()
    entered, resume = asyncio.Event(), asyncio.Event()

    async def connect(*_args, **_kwargs):
        if not entered.is_set():
            entered.set()
            await resume.wait()
            return stale
        return current

    monkeypatch.setattr(el, "ws_connect", connect)
    stream = p.open_stream()
    feed = asyncio.create_task(stream.feed("Old call."))
    await asyncio.wait_for(entered.wait(), 2)
    await p.close()
    await p.connect(cfg)
    resume.set()
    await asyncio.wait_for(asyncio.gather(feed, p._preconnect_task), 2)
    assert await _collect(stream) == b""
    assert stale.closed and not stale.sent
    assert p._ws is current and not current.sent
    fresh = p.open_stream()
    await fresh.feed("New call.")
    assert current.sent[-1]["inputs"][0]["text"] == "New call."
    await fresh.abort()


async def test_abort_during_registration_closes_without_sending_text(tts_factory, monkeypatch):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    registering, aborting, resume = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_send, original_close = ws.send, p._close_context

    async def delayed_registration(raw):
        if "voices" in json.loads(raw):
            registering.set()
            await resume.wait()
        await original_send(raw)

    async def close_context(ctx):
        aborting.set()
        await original_close(ctx)

    monkeypatch.setattr(ws, "send", delayed_registration)
    monkeypatch.setattr(p, "_close_context", close_context)
    feeding = asyncio.create_task(stream.feed("Too late."))
    await asyncio.wait_for(registering.wait(), timeout=2)
    aborted = asyncio.create_task(stream.abort())
    await asyncio.wait_for(aborting.wait(), timeout=2)
    resume.set()
    await asyncio.wait_for(asyncio.gather(feeding, aborted), timeout=2)
    await p._send_keepalive()
    assert ws.sent == [
        {"context_id": "ctx_1", "voices": ["test-voice"]},
        {"context_id": "ctx_1", "close_context": True},
    ]
    assert not p._dialogue_contexts
    assert await _collect(stream) == b""


async def test_end_prevents_pending_feed_from_reopening_context(tts_factory, monkeypatch):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    await stream.feed("First sentence")  # leave buffered text for end() to flush
    entered, resume = asyncio.Event(), asyncio.Event()
    original_send = p._send_text

    async def delayed_send(ctx, text, **kwargs):
        if text == "Too late.":
            entered.set()
            await resume.wait()
        await original_send(ctx, text, **kwargs)

    monkeypatch.setattr(p, "_send_text", delayed_send)
    pending = asyncio.create_task(stream.feed("Too late."))
    await asyncio.wait_for(entered.wait(), timeout=2)
    await stream.end()
    sent_at_end = list(ws.sent)
    resume.set()
    await asyncio.wait_for(pending, timeout=2)
    await p._send_keepalive()
    assert ws.sent == sent_at_end
    assert not p._dialogue_contexts


@pytest.mark.parametrize("model", ["eleven_v4", "eleven_v4_turbo", "eleven_v3_conversational"])
async def test_dialogue_voice_settings_register_each_context_not_url(tts_factory, model):
    p, ws, seen = await tts_factory(model, stability=0, similarity_boost=0.8)
    query = parse_qs(urlsplit(seen["uri"]).query)
    assert "stability" not in query
    assert "similarity_boost" not in query
    for _ in range(2):
        stream = p.open_stream()
        await stream.feed("Checking…")
        assert await stream.flush() is True
        await stream.feed("Done.")
        await stream.end()
    registrations = [m for m in ws.sent if "voices" in m]
    assert len(registrations) == 2
    assert all(m["voice_settings"] == {"stability": 0, "similarity_boost": 0.8} for m in registrations)
    assert all("voice_settings" not in m for m in ws.sent if "voices" not in m)
    first = [m for m in ws.sent if m["context_id"] == "ctx_1"]
    assert first[1]["flush"] is True
    assert "Done." == first[2]["inputs"][0]["text"]
    assert first[3] == {"context_id": "ctx_1", "close_context": True}


async def test_dialogue_omits_unset_voice_settings(tts_factory):
    p, ws, _ = await tts_factory(stability=None, similarity_boost=None)
    stream = p.open_stream()
    await stream.feed("Hello")
    assert "voice_settings" not in ws.sent[0]
    await stream.end()


_ALL_VOICE_SETTINGS = {"stability": 0.4, "similarity_boost": 0.8, "style": 0.2, "speed": 1.1, "use_speaker_boost": True}


@pytest.mark.parametrize("model", ["eleven_flash_v2_5", "eleven_multilingual_v2"])
async def test_multi_stream_voice_settings_ride_each_contexts_first_text_not_url(tts_factory, model):
    p, ws, seen = await tts_factory(model, **_ALL_VOICE_SETTINGS)
    query = parse_qs(urlsplit(seen["uri"]).query)
    assert not set(_ALL_VOICE_SETTINGS) & set(query)
    for _ in range(2):
        stream = p.open_stream()
        await stream.feed("Checking.")
        await stream.feed(" Done.")
        await stream.end()
    for context_id in ("ctx_1", "ctx_2"):
        texts = [m for m in ws.sent if m["context_id"] == context_id and "text" in m]
        assert len(texts) >= 2
        assert texts[0]["voice_settings"] == _ALL_VOICE_SETTINGS
        assert all("voice_settings" not in m for m in texts[1:])
    assert all("voice_settings" not in m for m in ws.sent if "text" not in m)


@pytest.mark.parametrize("model", ["eleven_v4_turbo", "eleven_v3_conversational"])
async def test_dialogue_names_the_voice_settings_it_cannot_send_once(tts_factory, model):
    with capture_logs() as logs:
        p, ws, _ = await tts_factory(model, **_ALL_VOICE_SETTINGS)
        for _ in range(2):
            stream = p.open_stream()
            await stream.feed("Hello.")
            await stream.end()
    dropped = [log for log in logs if log["event"] == "el_tts_voice_settings_dropped"]
    assert len(dropped) == 1
    assert dropped[0]["log_level"] == "warning"
    assert dropped[0]["dropped"] == ["style", "speed", "use_speaker_boost"]
    assert "VoiceConfig.tts_tempo" in dropped[0]["speed"]
    registrations = [m for m in ws.sent if "voices" in m]
    assert [m["voice_settings"] for m in registrations] == [{"stability": 0.4, "similarity_boost": 0.8}] * 2
    for key in ("style", "speed", "use_speaker_boost"):
        assert key not in json.dumps(ws.sent)


async def test_dialogue_warns_only_about_settings_that_are_set(tts_factory):
    with capture_logs() as logs:
        await tts_factory("eleven_v4_turbo", stability=0.4, similarity_boost=0.8, speed=None)
        await tts_factory("eleven_v4_turbo", style=0.3)
        await tts_factory("eleven_flash_v2_5", **_ALL_VOICE_SETTINGS)
    dropped = [log for log in logs if log["event"] == "el_tts_voice_settings_dropped"]
    assert [log["dropped"] for log in dropped] == [["style"]]
    assert "speed" not in dropped[0]


async def test_stream_flush_is_idempotent_until_more_text_is_fed(tts_factory):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    await stream.feed("Checking…")
    sent = list(ws.sent)
    await stream.flush()
    await stream.flush()
    assert ws.sent == sent
    await stream.feed("More text")
    await stream.flush()
    assert ws.sent[-1] == {"context_id": "ctx_1", "flush": True}
    sent = list(ws.sent)
    await stream.flush()
    assert ws.sent == sent
    await stream.end()
    assert ws.sent[len(sent) :] == [{"context_id": "ctx_1", "close_context": True}]


async def test_stream_drain_waits_for_all_flushed_audio_to_reach_consumer(tts_factory):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    await stream.feed("First.")
    await stream.feed("Second.")
    audio = stream.audio()
    drain = asyncio.create_task(stream.drain())
    ws.incoming.put_nowait({"context_id": "ctx_1", "audio": base64.b64encode(b"first").decode()})
    ws.incoming.put_nowait({"context_id": "ctx_1", "is_final_audio_for_turn": True})
    ws.incoming.put_nowait({"context_id": "ctx_1", "audio": base64.b64encode(b"second").decode()})
    assert await anext(audio) == b"first"
    assert not drain.done()
    assert await anext(audio) == b"second"
    assert not drain.done()
    ws.incoming.put_nowait({"context_id": "ctx_1", "is_final_audio_for_turn": True})
    pending = asyncio.create_task(anext(audio))
    try:
        assert await asyncio.wait_for(drain, 1)
        assert not pending.done(), "draining must not close the context"
        await stream.feed("Third.")
        ws.incoming.put_nowait({"context_id": "ctx_1", "audio": base64.b64encode(b"third").decode()})
        assert await asyncio.wait_for(pending, 1) == b"third"
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await audio.aclose()
        await stream.abort()


async def test_stream_drain_wakes_when_audio_ends_without_completion(tts_factory):
    p, ws, _ = await tts_factory()
    stream = p.open_stream()
    await stream.feed("Checking.")
    pump = asyncio.create_task(_collect(stream))
    drain = asyncio.create_task(stream.drain())
    ws.incoming.put_nowait({"context_id": "ctx_1", "is_final": True})
    await pump
    with pytest.raises(RuntimeError, match="before the flushed segment completed"):
        await asyncio.wait_for(drain, 1)


@pytest.mark.parametrize("final", ["On és la comanda 1002?", "On és la comanda mil dos."])
async def test_skipped_request_preserves_scribes_final(monkeypatch: pytest.MonkeyPatch, final: str) -> None:
    ws = _LiveScribeWs()

    async def connect(_uri: str, **_kw: Any) -> _LiveScribeWs:
        return ws

    monkeypatch.setattr(el, "ws_connect", connect)
    monkeypatch.setattr(el, "time", _Clock())
    stt = el.ElevenLabsRealtimeSTT(api_key="test-key")
    async with asyncio.timeout(5):
        await stt.connect(AudioInputConfig())
        try:
            events = stt.events()
            partial = "On és la comanda 1002?"
            await ws.deliver(_partial(partial, 0.97))
            assert (await anext(events)).type == "partial"
            assert ws.commits() == 1
            await ws.deliver({"message_type": "committed_transcript", "text": final})
            await stt.commit()
            assert ws.commits() == 1
            event = await anext(events)
            assert (event.type, event.text) == ("committed", final)
            assert stt._queue.empty()
        finally:
            await stt.close()
