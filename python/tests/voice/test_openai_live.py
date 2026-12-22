"""GPT-Live (full-duplex) session: wire events → VoiceSessionEvents, delegation → Agent → commentary.

Driven by a scripted FakeLiveTransport replaying the exact event shapes observed
against ``wss://api.openai.com/v1/live/sessions`` (2026-09-14). No network.
"""

import asyncio
import base64
import re
import time
from types import SimpleNamespace

import pytest
from timbal import Agent
from timbal.core.test_model import TestModel
from timbal.voice import (
    AgentStatus,
    AgentTextDelta,
    AgentTextDone,
    AudioOutput,
    DelegationCreated,
    DelegationResult,
    LiveSession,
    LiveSessionSummary,
    LiveTransport,
    SessionEnded,
    SessionError,
    SessionStarted,
    TranscriptCommitted,
    TranscriptEntry,
    TranscriptPartial,
    TurnMetricsEvent,
    VoiceSession,
    openai_live,
)
from timbal.voice.openai_live import OpenAILiveClient, default_delegation_prompt, split_for_append

SILENCE = b"\x00" * 4800
SPEECH = b"\x01\x02" * 2400


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def audio(data: bytes) -> dict:
    return {"type": "session.output_audio.delta", "delta": b64(data)}


def user(delta: str, start: int, end: int) -> dict:
    return {"type": "session.input_transcript.delta", "delta": delta, "start_ms": start, "end_ms": end, "event_id": "e"}


def agent_tx(delta: str, start: int, end: int) -> dict:
    return {
        "type": "session.output_transcript.delta",
        "delta": delta,
        "start_ms": start,
        "end_ms": end,
        "event_id": "e",
    }


def delegation(did: str, offset: int) -> dict:
    return {
        "type": "session.delegation.created",
        "offset_ms": offset,
        "delegation": {"id": did, "type": "delegation", "target": "client"},
        "event_id": "e",
    }


STARTED = {
    "type": "session.started",
    "event_id": "e",
    "client_event_id": "session_start",
    "session": {"id": "live_test", "model": "gpt-live-1", "status": "active"},
}
CLOSED = {"type": "session.closed", "event_id": "e", "reason": "close_requested", "usage": {"seconds": 20.0}}


class FakeLiveTransport(LiveTransport):
    """Replays a script. Markers: ``"<wait:commentary>"`` blocks until a commentary
    append arrived, ``"<wait:append>"`` until any commentary/thinking append,
    ``"<hold>"`` until :meth:`release`, a float sleeps. A wait marker is for an
    append sent since the marker before it: a second ``"<wait:commentary>"``
    waits for the second result, not for the first one again (it did, and a
    script then closed the session under a delegation that was still running).
    Ending a script without ``CLOSED`` simulates a socket drop; ``reconnect()``
    moves on to the next script in ``more_scripts``."""

    def __init__(self, script: list, *, end_after: bool = True, more_scripts: list[list] | None = None):
        self.scripts = [script, *(more_scripts or [])]
        self.gen = 0
        self.end_after = end_after
        self.sent: list[dict] = []
        self.audio: list[bytes] = []
        self.connected = False
        self.connect_count = 0
        self.closed = False
        self.close_count = 0
        self.reconnect_inputs: list[list[dict]] = []
        self.fail_reconnects = 0
        self._finalized = False
        self._commentary = asyncio.Event()
        self._append = asyncio.Event()
        self._release = asyncio.Event()

    async def connect(self):
        self.connect_count += 1
        self.connected = True
        return STARTED

    async def reconnect(self, *, input=None):
        if self.fail_reconnects > 0:
            self.fail_reconnects -= 1
            raise ConnectionError("still down")
        self.reconnect_inputs.append(list(input or []))
        self.gen += 1
        if self.gen >= len(self.scripts):
            raise ConnectionError("no more scripts")
        return {"type": "session.started", "session": {"id": f"live_test_{self.gen}"}}

    @property
    def finalized(self) -> bool:
        return self._finalized

    async def send_audio(self, chunk: bytes) -> None:
        self.audio.append(chunk)

    async def send(self, event: dict) -> None:
        self.sent.append(event)
        if event["type"] == "session.commentary.append":
            self._commentary.set()
        if event["type"] in ("session.commentary.append", "session.thinking.append"):
            self._append.set()

    async def events(self):
        for ev in self.scripts[self.gen]:
            if ev in ("<wait:commentary>", "<wait:append>"):
                flag = self._commentary if ev == "<wait:commentary>" else self._append
                await asyncio.wait_for(flag.wait(), 5)
                self._commentary.clear()
                self._append.clear()
                continue
            if ev == "<hold>":
                await self._release.wait()
                continue
            if isinstance(ev, float):
                await asyncio.sleep(ev)
                continue
            if ev.get("type") == "session.closed":
                self._finalized = True
            yield ev
        if self.end_after:
            return
        await asyncio.sleep(3600)

    def release(self) -> None:
        self._release.set()

    async def close(self, timeout: float = 15.0):  # noqa: ARG002
        self.close_count += 1
        self.closed = True
        self.close_reason = "close_requested"
        return {"seconds": 20.0}

    def commands(self, typ: str) -> list[dict]:
        return [e for e in self.sent if e["type"] == typ]


async def _mic():
    for _ in range(3):
        yield SILENCE
    await asyncio.sleep(3600)


async def _collect(session: LiveSession, timeout: float = 5.0):
    events = []

    async def go():
        async for ev in session.run(_mic()):
            events.append(ev)

    await asyncio.wait_for(go(), timeout)
    return events


def _types(events):
    return [e.type for e in events]


# ---------------------------------------------------------------------------


class TestAudioAndTranscripts:
    async def test_continuous_audio_forwarded_and_silence_optionally_dropped(self):
        script = [audio(SILENCE), audio(SPEECH), audio(SILENCE), CLOSED]
        t = FakeLiveTransport(script)
        events = await _collect(LiveSession(t, agent=None, on_delegation=None))
        outs = [e for e in events if isinstance(e, AudioOutput)]
        assert [len(o.data) for o in outs] == [4800, 4800, 4800]

        t2 = FakeLiveTransport(script)
        s2 = LiveSession(t2, drop_silence=True)
        events = await _collect(s2)
        outs = [e for e in events if isinstance(e, AudioOutput)]
        assert len(outs) == 1 and outs[0].data == SPEECH
        assert s2.speech_output_bytes == 4800
        assert events[0].type == "session_started" and events[-1].type == "session_ended"

    async def test_mic_audio_forwarded_to_transport(self):
        t = FakeLiveTransport([0.05, CLOSED])
        await _collect(LiveSession(t))
        assert t.audio and all(c == SILENCE for c in t.audio)
        assert t.connected and t.closed

    async def test_prepare_connects_once_and_run_does_not_reconnect(self):
        t = FakeLiveTransport([CLOSED])
        s = LiveSession(t)
        assert s.closed is False
        await s.prepare()
        assert t.connect_count == 1 and s.live_session_id == "live_test"
        assert re.fullmatch(r"[0-9a-f]{32}", s.session_id)  # ours, minted before connect
        events = await _collect(s)
        assert t.connect_count == 1
        assert events[0].type == "session_started" and events[-1].type == "session_ended"
        await s.close()
        assert s.closed is True

    async def test_prepared_call_abandoned_before_run_is_finalized_once(self):
        t = FakeLiveTransport([CLOSED])
        recorder = FakeRecorder()
        s = LiveSession(t, recorder=recorder)
        await s.prepare()
        await s.close()
        assert t.closed and s.usage_seconds == 20.0 and s.close_reason == "close_requested"
        await s.close()
        await s.prepare()
        assert _types(await _collect(s)) == ["session_ended"]
        assert (t.connect_count, t.close_count, len(recorder.saved)) == (1, 1, 1)
        assert not t.audio

    async def test_closed_call_cannot_open_a_socket(self):
        t = FakeLiveTransport([CLOSED])
        s = LiveSession(t)
        await s.close()
        await s.prepare()
        assert _types(await _collect(s)) == ["session_ended"]
        assert t.connect_count == 0

    @pytest.mark.parametrize("cancel_waiter", [False, True])
    async def test_close_while_preparing_still_releases_the_socket(self, cancel_waiter):
        connecting = asyncio.Event()
        finish = asyncio.Event()

        class Slow(FakeLiveTransport):
            async def connect(self):
                connecting.set()
                await finish.wait()
                return await super().connect()

        t = Slow([CLOSED])
        s = LiveSession(t)
        preparing = asyncio.create_task(s.prepare())
        await connecting.wait()
        closing = asyncio.create_task(s.close())
        await asyncio.sleep(0)
        assert s.closed
        if cancel_waiter:
            # LiveKit cancels the abandon timer as it leaves the room.
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
            closing = asyncio.create_task(s.close())
        finish.set()
        await asyncio.wait_for(asyncio.gather(preparing, closing), 2)
        assert (t.connect_count, t.close_count) == (1, 1)

    async def test_abandoned_event_stream_closes_transport(self):
        t = FakeLiveTransport(["<hold>"])
        s = LiveSession(t)
        stream = s.run(_mic())
        assert isinstance(await anext(stream), SessionStarted)
        await stream.aclose()
        assert s.closed and t.close_count == 1

    async def test_client_close_takes_reason_from_transport(self):
        # Client-initiated close: the dispatcher never sees session.closed.
        t = FakeLiveTransport(["<hold>"], end_after=False)
        s = LiveSession(t)

        async def drive():
            async for ev in s.run(_mic()):
                if isinstance(ev, SessionStarted):
                    await s.close()

        await asyncio.wait_for(drive(), 5)
        assert s.close_reason == "close_requested" and s.usage_seconds == 20.0

    async def test_user_fragments_group_into_a_row(self):
        script = [user(" Hi", 1600, 1800), user(" there", 1800, 2000), user(".", 2000, 2200), CLOSED]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=1000)
        events = await _collect(s)
        partials = [e.text for e in events if isinstance(e, TranscriptPartial)]
        assert partials == ["Hi", "Hi there", "Hi there."]
        committed = [e.text for e in events if isinstance(e, TranscriptCommitted)]
        assert committed == ["Hi there."]
        assert [(e.role, e.text) for e in s.transcript] == [("user", "Hi there.")]

    async def test_timeline_gap_splits_rows(self):
        script = [user(" One", 1000, 1200), user(" two", 5000, 5200), CLOSED]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=1000)
        events = await _collect(s)
        assert [e.text for e in events if isinstance(e, TranscriptCommitted)] == ["One", "two"]

    @pytest.mark.parametrize("second_start", [1200, 5000])
    async def test_already_fired_timer_cannot_commit_a_rearmed_row(self, second_start):
        s = LiveSession(FakeLiveTransport([]))
        await s._dispatch(user(" One", 1000, 1200))
        # Fire the old callback, but don't give its scheduled task a turn
        # until the next fragment has extended or replaced the row.
        s._row_timers["user"]._run()
        await s._dispatch(user(" two", second_start, second_start + 200))
        await asyncio.sleep(0)
        assert [e.text for e in s.transcript] == ([] if second_start == 1200 else ["One"])
        await s._close_row("user")
        assert [e.text for e in s.transcript] == (["One two"] if second_start == 1200 else ["One", "two"])

    async def test_wallclock_gap_closes_row_before_session_end(self):
        # Fragment, then wall-clock silence longer than row_gap_ms: the timer
        # finalizes the row so the UI gets a bubble without waiting for the
        # session to end. The next fragment is contiguous on the session clock
        # (100 ms), i.e. late delivery, not a new turn — it extends that row.
        script = [user(" First", 1000, 1200), 0.25, user(" Second", 1300, 1500), CLOSED]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=100, row_close_slack_ms=50)
        events = await _collect(s)
        committed = [(e.text, e.replace) for e in events if isinstance(e, TranscriptCommitted)]
        assert committed == [("First", False), ("First Second", True)]
        assert [e.text for e in s.transcript] == ["First Second"]

    async def test_delivery_jitter_does_not_split_a_row(self):
        # 400 ms on the session clock, but the second fragment arrives 0.9 s late (wall clock).
        # Timeline decides splits; the wall-clock timer (gap + slack) only finalizes.
        script = [user(" I live in", 1000, 1400), 0.9, user(" Barcelona", 1800, 2200), CLOSED]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=800, row_close_slack_ms=700)
        events = await _collect(s)
        assert [e.text for e in events if isinstance(e, TranscriptCommitted)] == ["I live in Barcelona"]

    async def test_assistant_row_emits_delta_done_and_timeline_metrics(self):
        script = [
            user(" Weather", 1000, 1200),
            user(" please", 1200, 1400),
            audio(SILENCE),
            agent_tx(" Checking", 2200, 2400),
            audio(SPEECH),
            agent_tx(".", 2400, 2600),
            CLOSED,
        ]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=1000)
        events = await _collect(s)
        assert [e.text for e in events if isinstance(e, AgentTextDelta)] == [" Checking", "."]
        done = [e for e in events if isinstance(e, AgentTextDone)]
        assert len(done) == 1 and done[0].text == "Checking." and done[0].run_id is None
        m = [e.metrics for e in events if isinstance(e, TurnMetricsEvent)]
        assert len(m) == 1
        # Session-timeline: assistant start 2200 − user end 1400.
        assert m[0].eou_to_first_audio_ms == 800.0
        assert m[0].turn_total_ms == 400.0
        assert m[0].audio_bytes == 4800  # only the non-silent frame during the row
        assert m[0].user_text_chars == len("Weather please")
        assert [(e.role, e.text) for e in s.transcript] == [("user", "Weather please"), ("assistant", "Checking.")]

    async def test_reply_start_commits_user_row_first(self):
        # Observed in the playground: the user row's wall-clock timer fired *after*
        # the reply's first fragment, so the reply came out before the ask and was
        # labelled an opener. The assistant starting after the user's last speech
        # is the turn boundary — commit, then delta.
        script = [user(" How are", 1000, 1200), user(" you?", 1200, 1500), agent_tx(" Great", 1900, 2100), CLOSED]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=1000, row_close_slack_ms=5000)
        events = await _collect(s)
        kinds = [e.type for e in events if e.type in ("transcript_committed", "agent_text_delta")]
        assert kinds == ["transcript_committed", "agent_text_delta"]

    async def test_late_user_fragment_extends_committed_row(self):
        # Tail of the user row lands after the reply already committed it.
        script = [
            user(" I live in", 1000, 1400),
            agent_tx(" Nice", 2000, 2200),  # commits "I live in"
            user(" Barce", 1400, 1600),  # contiguous with the closed row
            user("lona", 1600, 1800),
            CLOSED,
        ]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=800, row_close_slack_ms=100)
        events = await _collect(s)
        assert [(e.text, e.replace) for e in events if isinstance(e, TranscriptPartial)] == [
            ("I live in", False),
            ("I live in Barce", True),
            ("I live in Barcelona", True),
        ]
        committed = [(e.text, e.replace) for e in events if isinstance(e, TranscriptCommitted)]
        assert committed == [("I live in", False), ("I live in Barcelona", True)]
        assert [(e.role, e.text) for e in s.transcript if e.role == "user"] == [("user", "I live in Barcelona")]

    async def test_late_assistant_fragment_continues_done_row(self):
        # "How are you" ... [row closed by the timer] ... "?" — one bubble, not two.
        script = [
            agent_tx(" How are you", 1000, 1600),
            0.3,  # timer closes the row
            agent_tx("?", 1600, 1700),
            0.3,
            CLOSED,
        ]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=100, row_close_slack_ms=100)
        events = await _collect(s)
        deltas = [(e.text, e.continues) for e in events if isinstance(e, AgentTextDelta)]
        assert deltas == [(" How are you", False), ("?", True)]
        assert [e.text for e in events if isinstance(e, AgentTextDone)] == ["How are you", "How are you?"]
        assert len([e for e in events if isinstance(e, TurnMetricsEvent)]) == 1
        assert [(e.role, e.text) for e in s.transcript] == [("assistant", "How are you?")]
        # Seed for a replacement session carries the merged row once.
        assert [i["content"][0]["text"] for i in s.history_items()] == ["How are you?"]

    async def test_delegation_view_tidies_fragment_punctuation(self):
        # Real fragments: " Um", " .", "I tried..." → prompt line "Um. I tried" not "Um .I tried".
        script = [user(" Um", 1000, 1200), user(" .", 1200, 1250), user("I tried", 1300, 1700), CLOSED]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=800)
        await _collect(s)
        assert [f.delta for f in s.transcript_since_last_delegation()] == ["Um. I tried"]

    async def test_new_row_drops_leading_punctuation(self):
        script = [user(" Fine", 1000, 1200), user(". Actually", 3000, 3400), CLOSED]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=800)
        events = await _collect(s)
        assert [e.text for e in events if isinstance(e, TranscriptCommitted)] == ["Fine", "Actually"]

    async def test_overlapping_speakers_keep_independent_rows(self):
        script = [
            agent_tx(" The", 1000, 1200),
            user(" wait", 1100, 1300),
            agent_tx(" answer", 1200, 1400),
            user(" stop", 1300, 1500),
            CLOSED,
        ]
        s = LiveSession(FakeLiveTransport(script), row_gap_ms=1000)
        await _collect(s)
        roles = [(e.role, e.text) for e in s.transcript]
        assert ("assistant", "The answer") in roles and ("user", "wait stop") in roles

    async def test_error_event_is_nonfatal(self):
        script = [
            {"type": "error", "error": {"type": "invalid_request", "message": "bad append", "client_event_id": "x"}},
            user(" ok", 1000, 1200),
            CLOSED,
        ]
        events = await _collect(LiveSession(FakeLiveTransport(script)))
        errs = [e for e in events if isinstance(e, SessionError)]
        assert len(errs) == 1 and "bad append" in errs[0].message
        assert any(isinstance(e, TranscriptCommitted) for e in events)
        assert isinstance(events[-1], SessionEnded)

    async def test_usage_tracked_from_snapshots(self):
        script = [
            {"type": "session.usage.updated", "usage": {"seconds": 13.0}, "context_window": {"usage_ratio": 0.01}},
            CLOSED,
        ]
        s = LiveSession(FakeLiveTransport(script))
        await _collect(s)
        assert s.usage_seconds == 20.0 and s.close_reason == "close_requested"
        summary = LiveSessionSummary.from_session(s)
        assert summary.est_usd == round(20 / 60 * 0.05, 4)
        assert summary.live_session_id == "live_test" and summary.session_id == s.session_id
        assert summary.started_at is not None and summary.ended_at >= summary.started_at


class TestDelegation:
    @pytest.mark.parametrize(
        ("initial_text", "queued"),
        [
            ("order bravo", [user("order charlie", 6000, 6400), delegation("c", 6400)]),
            ("order", [user(" bravo", 3500, 3900), user("order charlie", 6000, 6400), delegation("c", 6400)]),
            ("order", [delegation("c", 6400), user(" bravo", 3500, 3900), user("order charlie", 6000, 6400)]),
        ],
        ids=["separate-rows", "late-tail", "both-transcripts-late"],
    )
    async def test_each_queued_delegation_keeps_its_own_request(self, initial_text, queued):
        class QueueTransport(FakeLiveTransport):
            async def send(self, event):
                # The first queue notice can be slower than the second one.
                if event["delegation_id"] == "b" and event["type"] == "session.thinking.append":
                    await asyncio.wait_for(self._append.wait(), 2)
                await super().send(event)

        async def handler(_session, did, prompt):
            if did == "a":
                t.release()
                await asyncio.wait_for(t._append.wait(), 2)  # a queued notice
            return prompt.splitlines()[-1]

        t = QueueTransport(
            [
                user("order alpha", 100, 400),
                delegation("a", 400),
                "<hold>",
                user(initial_text, 3000, 3400),
                delegation("b", 3400),
                *queued,
                "<wait:commentary>",
                CLOSED,
            ]
        )
        s = LiveSession(t, on_delegation=handler, stale_policy="drop", delegation_settle_ms=0)
        await _collect(s)
        assert [s.delegations[did]["prompt"].split("\n\n")[-1] for did in "abc"] == [
            "user: order alpha",
            "user: order bravo",
            "user: order charlie",
        ]
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["user: order charlie"]

    @pytest.mark.parametrize(
        ("initial_text", "fragments", "continuation"),
        [
            ("order bravo", [user("order charlie", 3450, 3900)], "order charlie"),
            ("order", [user(" bravo", 3450, 3650), user(" order charlie", 3800, 4300)], "bravo order charlie"),
            (
                "order bravo",
                [user(" Now check", 3500, 3900), user(" order Charlie", 3920, 4600)],
                "Now check order Charlie",
            ),
            ("book", [user(" Tuesday", 3410, 4200), user(" at noon", 4240, 4600)], "Tuesday at noon"),
        ],
    )
    async def test_one_run_per_request_with_unsplit_context(self, initial_text, fragments, continuation):
        calls = []

        async def handler(_session, did, prompt):
            calls.append((did, prompt))
            if did == "a":
                t.release()
                await asyncio.wait_for(t._append.wait(), 2)
            return f"answer {did}"

        t = FakeLiveTransport(
            [
                user("hello", 100, 400),
                delegation("a", 400),
                "<hold>",
                user(initial_text, 3000, 3400),
                delegation("b", 3400),
                *fragments,
                delegation("c", fragments[-1]["end_ms"]),
                "<wait:commentary>",
                CLOSED,
            ]
        )
        s = LiveSession(t, on_delegation=handler, stale_policy="drop", delegation_settle_ms=0)
        await _collect(s)
        assert [did for did, _ in calls] == ["a", "b", "c"]
        first, second = calls[1][1], calls[2][1]
        assert first.endswith(f"user: {initial_text}") and second.endswith(f"user: {continuation}")
        assert f"Later speech (context only): {continuation}" in first
        assert f"Earlier speech (context only): {initial_text}" in second
        assert all("Never repeat" in prompt for prompt in (first, second))
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["answer c"]

    @pytest.mark.parametrize("before_tail", [True, False])
    @pytest.mark.parametrize("offset", [6400, 4000])
    async def test_queued_tail_before_the_next_transcript(self, before_tail, offset):
        requests = []

        async def handler(_session, did, prompt):
            requests.append((did, prompt))
            if did == "a":
                t.release()
                await asyncio.wait_for(t._append.wait(), 2)
            return f"answer {did}"

        pair = [delegation("c", offset), user(" bravo", 3500, 3900)]
        t = FakeLiveTransport(
            [
                user("hello", 100, 400),
                delegation("a", 400),
                "<hold>",
                user("order", 3000, 3400),
                delegation("b", 3400),
                *(pair if before_tail else reversed(pair)),
                "<wait:commentary>",
                CLOSED,
            ]
        )
        s = LiveSession(t, on_delegation=handler, stale_policy="drop", delegation_settle_ms=0)
        await _collect(s)
        assert [did for did, _ in requests] == ["a", "b", "c"]
        first, second = requests[1][1], requests[2][1]
        if offset == 6400:  # no caller speech near the later request
            assert first.endswith("user: order bravo")
            assert "no transcript" in second and "bravo" not in second
        else:  # both requests fall in one speech row
            assert "Later speech (context only): bravo" in first
            assert "Earlier speech (context only): order" in second

    async def test_agent_answers_delegation_via_commentary(self):
        script = [
            user(" Hi", 1600, 1800),
            user(" there", 1800, 2000),
            user(". What's the", 2400, 2800),
            user(" weather in Barcelona", 3000, 3600),
            delegation("item_1", 3600),
            agent_tx(" Checking.", 3800, 4000),
            "<wait:commentary>",
            agent_tx(" Barcelona is sunny.", 7600, 8400),
            CLOSED,
        ]
        t = FakeLiveTransport(script)
        model = TestModel(responses=["Barcelona: 24°C, sunny, light sea breeze."])
        agent = Agent(name="backend", model=model, tools=[])
        s = LiveSession(t, agent, row_gap_ms=1000)
        events = await _collect(s)

        created = [e for e in events if isinstance(e, DelegationCreated)]
        assert len(created) == 1 and created[0].delegation_id == "item_1"
        # Prompt is rebuilt from the transcript (wire event carries no text).
        assert "user: Hi there. What's the weather in Barcelona" in created[0].prompt

        comm = t.commands("session.commentary.append")
        assert len(comm) == 1
        assert comm[0]["delegation_id"] == "item_1"
        assert comm[0]["content"] == "Barcelona: 24°C, sunny, light sea breeze."

        result = [e for e in events if isinstance(e, DelegationResult)][0]
        assert result.text.startswith("Barcelona: 24") and result.run_id and result.error is None
        assert model.call_count == 1
        assert s.delegations["item_1"]["status"] == "done"
        # The agent's text is NOT an AgentTextDone — only voiced transcript is.
        assert [e.text for e in events if isinstance(e, AgentTextDone)] == ["Checking.", "Barcelona is sunny."]

    @pytest.mark.parametrize("origin", ["live", "reconnected", "tap"])
    async def test_tool_calls_surface_as_status_and_quiet_thinking(self, origin):
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message

        def lookup(city: str) -> str:
            """Look up weather."""
            return f"sunny in {city}"

        tool_turn = Message(
            role="assistant",
            content=[ToolUseContent(id="c1", name="lookup", input={"city": "BCN"})],
            stop_reason="tool_use",
        )
        model = TestModel(responses=[tool_turn, "It's sunny in Barcelona."])
        agent = Agent(name="backend", model=model, tools=[lookup])
        start = [user(" weather", 1000, 1400), delegation("item_2", 1400)]
        end = ["<wait:commentary>", CLOSED]
        if origin == "reconnected":
            # No yield between dispatching item_2 and replacing its socket.
            t = FakeLiveTransport(start, more_scripts=[end])
        else:
            t = FakeLiveTransport(end if origin == "tap" else start + end)
        s = LiveSession(t, agent, reconnect_backoff_secs=(0.0,), delegation_settle_ms=0)

        async def drive():
            events = []
            async for ev in s.run(_mic()):
                events.append(ev)
                if origin == "tap" and isinstance(ev, SessionStarted):
                    assert await s.submit_user_text("weather")
            return events

        events = await asyncio.wait_for(drive(), 5)

        statuses = [e.text for e in events if isinstance(e, AgentStatus)]
        assert any("lookup" in s for s in statuses)
        thinking = t.commands("session.thinking.append")
        wire_id = "item_2" if origin == "live" else None
        assert [th["delegation_id"] for th in thinking if "lookup" in th["content"]] == [wire_id]
        comm = t.commands("session.commentary.append")
        assert comm and comm[-1]["content"] == "It's sunny in Barcelona."
        assert comm[-1]["delegation_id"] == wire_id
        assert [e.delegation_id for e in events if isinstance(e, DelegationResult)] == [
            "app_answer_1" if origin == "tap" else "item_2"
        ]
        assert model.call_count == 2

    async def test_memory_chains_across_delegations(self):
        seen: list[int] = []

        def handler(messages):
            seen.append(len(messages))
            return f"reply {len(seen)}"

        agent = Agent(name="backend", model=TestModel(handler=handler), tools=[])
        script = [
            user(" first", 1000, 1200),
            delegation("d1", 1200),
            "<wait:commentary>",
            user(" second", 5000, 5200),
            delegation("d2", 5200),
            "<wait:commentary>",
            CLOSED,
        ]
        t = FakeLiveTransport(script)
        s = LiveSession(t, agent, row_gap_ms=1000)
        events = await _collect(s)
        results = [e for e in events if isinstance(e, DelegationResult)]
        assert [r.text for r in results] == ["reply 1", "reply 2"]
        # Second run sees the first exchange in memory (user, assistant, user).
        assert seen == [1, 3]
        # Second prompt only carries transcript since the first delegation.
        prompts = [e.prompt for e in events if isinstance(e, DelegationCreated)]
        assert "first" in prompts[0] and "first" not in prompts[1] and "second" in prompts[1]

    @pytest.mark.parametrize(
        "leak",
        [
            'check_slot{"day":"lundi"}\n\nIl reste une place.',
            'Un momento.\ncheck_slot ({"day": "martes"})\nConfirmada.',
            'functions.check_slot {"day":"dimarts"}\n\nJa està reservada.',
        ],
    )
    async def test_unexecuted_tool_text_is_neither_spoken_nor_remembered(self, leak):
        calls = []
        seen = []

        def check_slot(day: str) -> str:
            calls.append(day)
            return "full"

        def reply(messages):
            seen.append(len(messages))
            return leak if len(seen) == 1 else "Which day?"

        agent = Agent(name="backend", model=TestModel(handler=reply), tools=[check_slot])
        script = [
            user(" any openings?", 1000, 1200),
            delegation("d1", 1200),
            "<wait:commentary>",
            user(" next week?", 5000, 5200),
            delegation("d2", 5200),
            "<wait:commentary>",
            CLOSED,
        ]
        t = FakeLiveTransport(script)
        events = await _collect(LiveSession(t, agent, delegation_settle_ms=0))
        results = [e for e in events if isinstance(e, DelegationResult)]
        assert [c["content"] for c in t.commands("session.commentary.append")] == [openai_live._NO_ANSWER, "Which day?"]
        assert results[0].error == "unverified_tool_call"
        assert results[0].text == openai_live._NO_ANSWER and results[0].run_id is not None
        assert calls == [] and seen == [1, 1]

    @pytest.mark.parametrize("reply", ["Which day?", "We close at six.", "The code is {B2}.", "Use check_slot later."])
    async def test_plain_answer_with_tools_needs_no_lookup(self, reply):
        def check_slot(day: str) -> str:
            return day

        agent = Agent(name="backend", model=TestModel(responses=[reply]), tools=[check_slot])
        t = FakeLiveTransport([user(" help", 1000, 1200), delegation("d", 1200), "<wait:commentary>", CLOSED])
        events = await _collect(LiveSession(t, agent, delegation_settle_ms=0))
        result = next(e for e in events if isinstance(e, DelegationResult))
        assert result.text == reply and result.error is None

    async def test_leaked_followup_preserves_a_real_action_without_repeating_it(self):
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message

        bookings = []

        def reserve(day: str) -> str:
            bookings.append(day)
            return "Reserved"

        native = Message(
            role="assistant",
            content=[ToolUseContent(id="c1", name="reserve", input={"day": "Monday"})],
            stop_reason="tool_use",
        )
        model = TestModel(responses=[native, 'reserve{"day":"Thursday"}\nBoth reserved.'])
        backend = Agent(name="calendar", model=model, tools=[reserve])
        t = FakeLiveTransport([user(" book Monday", 1000, 1200), delegation("d", 1200), "<wait:commentary>", CLOSED])
        session = LiveSession(t, backend, delegation_settle_ms=0)
        events = await _collect(session)
        result = next(e for e in events if isinstance(e, DelegationResult))
        assert bookings == ["Monday"]
        assert result.text == openai_live._NO_ANSWER and result.error == "unverified_tool_call"
        assert session._last_run_context is not None and session._last_run_context.id == result.run_id

    async def test_an_agent_run_with_no_text_still_answers_the_delegation(self):
        """Seen on gpt-live-1.2: nothing appended, the voice model kept saying the lookup was taking a while."""
        agent = Agent(name="backend", model=TestModel(responses=[""]), tools=[])
        script = [user(" how is order 1002?", 1000, 1800), delegation("d1", 1800), "<wait:commentary>", CLOSED]
        t = FakeLiveTransport(script)
        events = await _collect(LiveSession(t, agent, delegation_settle_ms=0))
        comm = t.commands("session.commentary.append")
        assert [(c["delegation_id"], c["content"]) for c in comm] == [("d1", openai_live._NO_ANSWER)]
        # It may not say nothing was done: a tool of the run can have acted before the empty answer.
        assert "not known" in openai_live._NO_ANSWER and "nothing was done" not in openai_live._NO_ANSWER.lower()
        result = next(e for e in events if isinstance(e, DelegationResult))
        assert (result.text, result.error, result.spoken) == (openai_live._NO_ANSWER, "empty", True)
        assert result.run_id is not None  # the run happened: the next delegation continues it

    async def test_an_empty_answer_with_a_hangup_waiting_is_not_reported(self, monkeypatch):
        """The call is leaving: "no answer came back" and then a dead line would be worse than the silence."""
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0.1)

        def handler(_messages):
            s.end_call()
            return ""

        agent = Agent(name="backend", model=TestModel(handler=handler), tools=[])
        t = FakeLiveTransport([user(" bye", 1000, 1400), delegation("d1", 1400), "<hold>"], end_after=False)
        s = LiveSession(t, agent, delegation_settle_ms=0)
        events = await _collect(s)
        assert isinstance(events[-1], SessionEnded)
        assert t.commands("session.commentary.append") == []
        result = next(e for e in events if isinstance(e, DelegationResult))
        assert (result.text, result.error, result.spoken) == ("", None, False)

    async def test_failed_transfer_releases_the_empty_answer(self, monkeypatch):
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0)

        async def fail(_to):
            raise RuntimeError("carrier said no")

        def handler(_messages):
            s.transfer_call("+34931234567")
            return ""

        agent = Agent(name="backend", model=TestModel(handler=handler))
        t = FakeLiveTransport([delegation("d1", 1400), "<wait:commentary>", CLOSED])
        s = LiveSession(t, agent)
        s.call_transferer = fail
        events = await _collect(s)
        assert [(c["delegation_id"], c["content"]) for c in t.commands("session.commentary.append")] == [
            ("d1", openai_live._NO_ANSWER)
        ]
        assert [(e.error, e.spoken) for e in events if isinstance(e, DelegationResult)] == [("empty", True)]

    async def test_new_request_cancels_hangup_and_both_empty_runs_are_answered(self):
        def handler(_messages):
            if not t._release.is_set():
                s.end_call()
                t.release()
            return ""

        agent = Agent(name="backend", model=TestModel(handler=handler))
        t = FakeLiveTransport([delegation("d1", 1400), "<hold>", delegation("d2", 3600), "<wait:commentary>", CLOSED])
        s = LiveSession(t, agent)
        events = await _collect(s)
        assert [(c["delegation_id"], c["content"]) for c in t.commands("session.commentary.append")] == [
            ("d2", openai_live._NO_ANSWER)
        ]
        assert any(
            c["delegation_id"] == "d1" and openai_live._NO_ANSWER in c["content"]
            for c in t.commands("session.thinking.append")
        )
        assert sorted((e.delegation_id, e.spoken) for e in events if isinstance(e, DelegationResult)) == [
            ("d1", False),
            ("d2", True),
        ]

    async def test_a_handler_that_returns_nothing_is_left_to_answer_on_its_own(self):
        async def handler(session, _did, _prompt):
            await session.say("Order 1002 is out for delivery.")

        script = [user(" how is order 1002?", 1000, 1800), delegation("d1", 1800), "<wait:commentary>", 0.05, CLOSED]
        t = FakeLiveTransport(script)
        events = await _collect(LiveSession(t, on_delegation=handler, delegation_settle_ms=0))
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["Order 1002 is out for delivery."]
        result = next(e for e in events if isinstance(e, DelegationResult))
        assert (result.text, result.error, result.spoken) == ("", None, False)

    async def test_custom_on_delegation_handler_and_chunking(self):
        long_text = " ".join(f"Sentence number {i} is here." for i in range(120))

        async def handler(_session, _did, _prompt):
            return long_text

        script = [user(" go", 1000, 1200), delegation("d", 1200), "<wait:commentary>", 0.05, CLOSED]
        t = FakeLiveTransport(script)
        events = await _collect(LiveSession(t, on_delegation=handler, row_gap_ms=1000))
        comm = t.commands("session.commentary.append")
        assert len(comm) > 1 and all(len(c["content"]) <= 1400 for c in comm)
        assert " ".join(c["content"] for c in comm) == long_text
        assert [e for e in events if isinstance(e, DelegationResult)][0].text == long_text

    async def test_no_backend_still_answers(self):
        script = [delegation("d", 100), "<wait:commentary>", CLOSED]
        t = FakeLiveTransport(script)
        await _collect(LiveSession(t))
        comm = t.commands("session.commentary.append")
        assert comm and "No backend" in comm[0]["content"]

    async def test_agent_failure_becomes_spoken_apology_and_error(self):
        async def boom(_session, _did, _prompt):
            raise RuntimeError("db down")

        script = [delegation("d", 100), "<wait:commentary>", CLOSED]
        t = FakeLiveTransport(script)
        events = await _collect(LiveSession(t, on_delegation=boom))
        res = [e for e in events if isinstance(e, DelegationResult)][0]
        assert res.error == "db down" and "Apologize" in res.text
        assert t.commands("session.commentary.append")[0]["delegation_id"] == "d"

    async def test_responses_delegation_is_surfaced_not_run(self):
        script = [
            {
                "type": "session.delegation.created",
                "offset_ms": 100,
                "delegation": {"id": "r1", "type": "delegation", "target": "responses", "response_id": "resp_1"},
            },
            {
                "type": "response.event",
                "delegation_id": "r1",
                "event": {"type": "response.output_text.delta", "delta": "The forecast is"},
            },
            CLOSED,
        ]
        t = FakeLiveTransport(script)
        events = await _collect(LiveSession(t, on_delegation=None))
        assert [e.delegation_id for e in events if isinstance(e, DelegationCreated)] == ["r1"]
        assert not t.commands("session.commentary.append")
        assert any(isinstance(e, AgentStatus) and "forecast" in e.text for e in events)

    async def test_control_helpers_send_expected_commands(self):
        t = FakeLiveTransport(["<hold>", CLOSED])
        s = LiveSession(t)

        async def drive():
            async for ev in s.run(_mic()):
                if isinstance(ev, SessionStarted):
                    await s.greet("Greet in Catalan, then listen.")
                    await s.context("Caller is on the checkout page.")
                    t.release()

        await asyncio.wait_for(drive(), 5)
        types = [e["type"] for e in t.sent]
        assert types[:3] == ["session.instructions.append", "session.commentary.append", "session.thinking.append"]
        assert all(e["delegation_id"] is None for e in t.sent[:3])


class TestStaleResults:
    @pytest.mark.parametrize("failure", [TimeoutError(), RuntimeError("unavailable")])
    @pytest.mark.parametrize("policy", ["thinking", "drop"])
    async def test_superseded_failure_is_not_spoken(self, failure, policy):
        async def handler(_session, did, _prompt):
            if did == "old":
                t.release()
                await asyncio.wait_for(t._append.wait(), 2)  # the new request is queued
                raise failure
            return "Current answer"

        t = FakeLiveTransport([delegation("old", 100), "<hold>", delegation("new", 2200)], end_after=False)
        s = LiveSession(t, on_delegation=handler, stale_policy=policy)
        async with asyncio.timeout(5):
            async for event in s.run(_mic()):
                if isinstance(event, DelegationResult) and event.delegation_id == "new":
                    await s.close()
        old = s.delegations["old"]
        assert old["status"] == "error" and old["stale"] and not old["spoken"]
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["Current answer"]
        quiet = [c for c in t.commands("session.thinking.append") if c["delegation_id"] == "old"]
        assert bool(quiet) == (policy == "thinking")

    async def test_substantive_caller_speech_routes_result_to_thinking(self):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "Barcelona: 24C and sunny."

        script = [
            user(" weather in Barcelona", 1000, 1600),
            delegation("d1", 1600),
            0.05,  # the prompt is cut here: what follows was not in it
            # Caller changes their mind while the backend works.
            user(" actually forget that, book me a table for two tonight", 3000, 5000),
            0.05,
            "<release>",
            "<wait:append>",
            CLOSED,
        ]
        t = _ReleasingTransport(script, gate)
        # No settle wait: the script delivers in one burst what a call spreads over seconds.
        events = await _collect(LiveSession(t, on_delegation=slow, delegation_settle_ms=0))
        assert not t.commands("session.commentary.append")
        th = t.commands("session.thinking.append")
        assert len(th) == 1 and th[0]["delegation_id"] == "d1"
        assert "Late result" in th[0]["content"] and "book me a table" in th[0]["content"]
        assert th[0]["content"].endswith("Barcelona: 24C and sunny.")
        res = [e for e in events if isinstance(e, DelegationResult)][0]
        assert res.stale is True and res.spoken is False and res.text == "Barcelona: 24C and sunny."

    @pytest.mark.parametrize("correction", ["No.", "Nope!", "Wait", "One moment", "Hold on"])
    async def test_short_correction_prevents_spoken_result(self, correction):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "Sunny."

        script = [
            user(" weather", 1000, 1400),
            delegation("d1", 1400),
            0.0,
            user(correction, 3000, 3200),
            "<release>",
            "<wait:append>",
            CLOSED,
        ]
        t = _ReleasingTransport(script, gate)
        events = await _collect(LiveSession(t, on_delegation=slow, delegation_settle_ms=0))
        assert not t.commands("session.commentary.append")
        assert correction in t.commands("session.thinking.append")[0]["content"]
        assert next(e for e in events if isinstance(e, DelegationResult)).stale

    async def test_backchannel_does_not_make_result_stale(self):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "Sunny."

        script = [
            user(" weather", 1000, 1400),
            delegation("d1", 1400),
            0.0,
            user(" okay,", 3000, 3200),
            user(" thanks", 3200, 3400),
            0.05,
            "<release>",
            "<wait:commentary>",
            CLOSED,
        ]
        t = _ReleasingTransport(script, gate)
        events = await _collect(LiveSession(t, on_delegation=slow, delegation_settle_ms=0))
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["Sunny."]
        res = [e for e in events if isinstance(e, DelegationResult)][0]
        assert res.stale is False and res.spoken is True

    async def test_drop_policy_discards_stale_result(self):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "Sunny."

        script = [
            delegation("d1", 1000),
            0.05,
            user(" never mind, different question entirely", 2000, 3500),
            0.05,
            "<release>",
            0.05,
            CLOSED,
        ]
        t = _ReleasingTransport(script, gate)
        events = await _collect(LiveSession(t, on_delegation=slow, stale_policy="drop", delegation_settle_ms=0))
        assert not t.commands("session.commentary.append") and not t.commands("session.thinking.append")
        res = [e for e in events if isinstance(e, DelegationResult)][0]
        assert res.stale is True and res.spoken is False

    async def test_speak_policy_ignores_staleness(self):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "Sunny."

        script = [
            delegation("d1", 1000),
            user(" never mind, different question entirely", 2000, 3500),
            0.05,
            "<release>",
            "<wait:commentary>",
            CLOSED,
        ]
        t = _ReleasingTransport(script, gate)
        events = await _collect(LiveSession(t, on_delegation=slow, stale_policy="speak"))
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["Sunny."]
        assert [e for e in events if isinstance(e, DelegationResult)][0].stale is False

    async def test_newer_delegation_makes_earlier_result_quiet(self):
        async def handler(_s, did, _p):
            await asyncio.sleep(0.02)
            return f"answer for {did}"

        script = [delegation("d1", 1000), delegation("d2", 1100), 0.3, CLOSED]
        t = FakeLiveTransport(script)
        events = await _collect(LiveSession(t, on_delegation=handler))
        th = t.commands("session.thinking.append")
        comm = t.commands("session.commentary.append")
        # d1 (superseded) → thinking; d2 (latest) → spoken. The "queued" note for d2 is thinking too.
        assert [c["delegation_id"] for c in comm] == ["d2"]
        assert any(c["delegation_id"] == "d1" and "answer for d1" in c["content"] for c in th)
        results = {e.delegation_id: e for e in events if isinstance(e, DelegationResult)}
        assert results["d1"].stale and not results["d1"].spoken
        assert not results["d2"].stale and results["d2"].spoken


class _ReleasingTransport(FakeLiveTransport):
    """``"<release>"`` marker sets the given gate (lets a blocked backend finish mid-script)."""

    def __init__(self, script, gate: asyncio.Event, **kw):
        super().__init__(script, **kw)
        self._gate = gate

    async def events(self):
        for ev in self.scripts[self.gen]:
            if ev == "<release>":
                self._gate.set()
                await asyncio.sleep(0)
                continue
            if ev in ("<wait:commentary>", "<wait:append>"):
                flag = self._commentary if ev == "<wait:commentary>" else self._append
                await asyncio.wait_for(flag.wait(), 5)
                self._commentary.clear()
                self._append.clear()
                continue
            if isinstance(ev, float):
                await asyncio.sleep(ev)
                continue
            if ev.get("type") == "session.closed":
                self._finalized = True
            yield ev


class TestReconnect:
    @pytest.mark.parametrize("attempts", [0, 1])
    async def test_terminal_drop_banks_once_before_retry(self, monkeypatch, attempts):
        now = 100.0
        monkeypatch.setattr(openai_live, "time", SimpleNamespace(monotonic=lambda: now, time=time.time))

        class Dropped(FakeLiveTransport):
            async def reconnect(self, **kwargs):
                nonlocal now
                now += 10  # time with no session
                return await super().reconnect(**kwargs)

            async def close(self, timeout=15):  # noqa: ARG002
                return None

        t = Dropped(["<hold>"])
        s = LiveSession(t, reconnect_attempts=attempts, reconnect_backoff_secs=(0.0,))
        async with asyncio.timeout(5):
            async for event in s.run(_mic()):
                if isinstance(event, SessionStarted):
                    now += 8
                    t.release()
        assert s.usage_confirmed is False and s.usage_seconds == 8

    async def test_final_zero_usage_overrides_snapshot_and_cleanup(self):
        t = FakeLiveTransport(
            [
                {"type": "session.usage.updated", "usage": {"seconds": 2}},
                {**CLOSED, "usage": {"seconds": 0.0}},
            ]
        )
        s = LiveSession(t)
        await _collect(s)
        assert s.usage_confirmed is True and s.usage_seconds == 0.0

    async def test_retry_downtime_does_not_count_as_voice_usage(self, monkeypatch):
        now = 100.0
        monkeypatch.setattr(openai_live, "time", SimpleNamespace(monotonic=lambda: now, time=time.time))

        class SlowReconnect(FakeLiveTransport):
            async def reconnect(self, **kwargs):
                nonlocal now
                now += 30
                return await super().reconnect(**kwargs)

        t = SlowReconnect([{"type": "session.usage.updated", "usage": {"seconds": 12}}], more_scripts=[[CLOSED]])
        s = LiveSession(t, reconnect_backoff_secs=(0.0,))
        await _collect(s)
        assert s.usage_seconds == 32 and s.usage_confirmed is False

    async def test_drop_reconnects_with_transcript_seed_and_continues(self):
        first = [
            user(" Hi", 1000, 1200),
            user(" there", 1200, 1400),
            agent_tx(" Hello!", 2000, 2400),
            0.05,
            # socket drops here (no CLOSED)
        ]
        second = [user(" still here?", 500, 900), CLOSED]
        t = FakeLiveTransport(first, more_scripts=[second])
        s = LiveSession(t, reconnect_backoff_secs=(0.0,))
        events = await _collect(s)

        statuses = [e.text for e in events if isinstance(e, AgentStatus)]
        assert statuses == ["Reconnecting…", "Reconnected"]
        assert not [e for e in events if isinstance(e, SessionError)]
        assert s.reconnects == 1 and s.live_session_id == "live_test_1"
        seed = t.reconnect_inputs[0]
        assert [(i["role"], i["content"][0]["type"], i["content"][0]["text"]) for i in seed] == [
            ("user", "input_text", "Hi there"),
            ("assistant", "output_text", "Hello!"),
        ]
        # Rows straddling the drop were closed; the new session's fragments start fresh rows.
        assert [e.text for e in events if isinstance(e, TranscriptCommitted)] == ["Hi there", "still here?"]
        assert [(e.role, e.text) for e in s.transcript] == [
            ("user", "Hi there"),
            ("assistant", "Hello!"),
            ("user", "still here?"),
        ]
        assert isinstance(events[-1], SessionEnded)

    async def test_open_row_is_seeded_and_mic_keeps_flowing(self):
        first = [user(" unfinished", 1000, 1400)]  # drop with an open user row
        second = [CLOSED]
        t = FakeLiveTransport(first, more_scripts=[second])
        s = LiveSession(t, reconnect_backoff_secs=(0.0,), row_gap_ms=10_000)
        await _collect(s)
        assert t.reconnect_inputs[0][0]["content"][0]["text"] == "unfinished"
        assert len(t.audio) >= 3  # uplink was never torn down

    async def test_reconnect_retries_with_backoff_then_succeeds(self):
        t = FakeLiveTransport([0.01], more_scripts=[[CLOSED]])
        t.fail_reconnects = 2
        s = LiveSession(t, reconnect_attempts=3, reconnect_backoff_secs=(0.0, 0.01, 0.01))
        events = await _collect(s)
        assert s.reconnects == 1
        assert not [e for e in events if isinstance(e, SessionError)]

    async def test_reconnect_gives_up_after_attempts(self):
        t = FakeLiveTransport([0.01], more_scripts=[[CLOSED]])
        t.fail_reconnects = 5
        s = LiveSession(t, reconnect_attempts=2, reconnect_backoff_secs=(0.0,))
        events = await _collect(s)
        errs = [e.message for e in events if isinstance(e, SessionError)]
        assert len(errs) == 1 and "reconnect failed" in errs[0]
        assert s.reconnects == 0 and isinstance(events[-1], SessionEnded)

    async def test_reconnect_disabled_reports_lost_connection(self):
        t = FakeLiveTransport([0.01])
        events = await _collect(LiveSession(t, reconnect_attempts=0))
        assert [e.message for e in events if isinstance(e, SessionError)] == ["GPT-Live connection lost"]
        assert not t.reconnect_inputs

    async def test_transport_without_reconnect_support(self):
        class Plain(FakeLiveTransport):
            async def reconnect(self, *, input=None):
                raise NotImplementedError

        events = await _collect(LiveSession(Plain([0.01]), reconnect_backoff_secs=(0.0,)))
        errs = [e.message for e in events if isinstance(e, SessionError)]
        assert len(errs) == 1 and "cannot reconnect" in errs[0]

    async def test_server_initiated_close_is_final(self):
        closed = {**CLOSED, "reason": "safety_violation"}
        t = FakeLiveTransport([user(" hi", 0, 200), closed], more_scripts=[[CLOSED]])
        s = LiveSession(t, reconnect_backoff_secs=(0.0,))
        events = await _collect(s)
        errs = [e.message for e in events if isinstance(e, SessionError)]
        assert errs == ["GPT-Live session closed by server: safety_violation"]
        assert s.reconnects == 0 and not t.reconnect_inputs

    async def test_delegation_in_flight_answers_into_new_session(self):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "late but valid"

        first = [user(" order status", 1000, 1600), delegation("d1", 1600), 0.02]  # drop
        second = [0.02, "<release>", "<wait:commentary>", CLOSED]
        t = _ReleasingTransport(first, gate, more_scripts=[second])
        s = LiveSession(t, on_delegation=slow, reconnect_backoff_secs=(0.0,))
        events = await _collect(s)
        assert s.reconnects == 1
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["late but valid"]
        assert t.commands("session.commentary.append")[0]["delegation_id"] is None
        result = next(e for e in events if isinstance(e, DelegationResult))
        assert result.spoken and result.delegation_id == "d1"

    @staticmethod
    def _dropping_transport(gate: asyncio.Event, *, lag: float, reconnect_delay: float = 0.2):
        """Socket dies after the first script; ``lag`` is how long the reader
        takes to notice (events() returning) after sends already fail."""

        class _DroppingTransport(FakeLiveTransport):
            down = False

            async def events(self):
                async for ev in super().events():
                    yield ev
                if not self._finalized:
                    self.down = True
                    gate.set()
                    if lag:
                        await asyncio.sleep(lag)

            async def reconnect(self, *, input=None):
                await asyncio.sleep(reconnect_delay)
                started = await super().reconnect(input=input)
                self.down = False
                return started

            async def send(self, event):
                if self.down:
                    raise ConnectionError("socket closed")
                await super().send(event)

        return _DroppingTransport

    @pytest.mark.parametrize("lag", [0.0, 0.1, 0.6])
    async def test_result_finishing_while_socket_is_down_lands_on_new_session(self, lag):
        # Bugbot: a delegation that completes during the outage used to hit the
        # dead transport, swallow the error and never speak. lag=0: the reader
        # already noticed the drop (delivery waits for the reconnect). lag>0:
        # the socket is dead but the reader has not returned yet — the first
        # send raises and the retry waits for the *next generation*, however
        # long the reader takes (0.6 s beat the old fixed 0.25 s grace).
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "late but valid"

        first = [user(" order status", 1000, 1600), delegation("d1", 1600)]  # drop after
        second = ["<wait:commentary>", CLOSED]
        t = self._dropping_transport(gate, lag=lag)(first, more_scripts=[second])
        s = LiveSession(t, on_delegation=slow, reconnect_backoff_secs=(0.0,))
        events = await _collect(s)
        assert s.reconnects == 1
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["late but valid"]
        assert t.commands("session.commentary.append")[0]["delegation_id"] is None
        assert [e for e in events if isinstance(e, DelegationResult)][0].spoken is True

    async def test_result_retry_gives_up_promptly_when_reconnect_fails(self):
        # Send fails, reader notices late, reconnect never succeeds: the retry
        # must drop when the session ends — not sit out the reconnect budget.
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "never spoken"

        first = [user(" hi", 1000, 1200), delegation("d1", 1200)]
        t = self._dropping_transport(gate, lag=0.1)(first)  # no more scripts → reconnect raises
        t.fail_reconnects = 0
        s = LiveSession(t, on_delegation=slow, reconnect_attempts=1, reconnect_backoff_secs=(0.0,))
        events = await asyncio.wait_for(_collect(s, timeout=5.0), 6.0)
        assert not t.commands("session.commentary.append")
        result = [e for e in events if isinstance(e, DelegationResult)]
        assert result and result[0].spoken is False

    async def test_result_after_session_over_is_dropped_not_hung(self):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "too late"

        t = FakeLiveTransport([user(" hi", 1000, 1200), delegation("d1", 1200), 0.02])  # drop, no reconnect
        s = LiveSession(t, on_delegation=slow, reconnect_attempts=0)

        async def go():
            async for _ in s.run(_mic()):
                pass

        await asyncio.wait_for(go(), 5)
        gate.set()
        await asyncio.sleep(0.05)
        assert not t.commands("session.commentary.append")

    async def test_usage_accumulates_across_generations_and_is_unconfirmed(self):
        first = [
            {"type": "session.usage.updated", "usage": {"seconds": 12.0}, "context_window": {"usage_ratio": 0.01}},
            0.01,  # drop
        ]
        second = [CLOSED]  # usage 20.0
        t = FakeLiveTransport(first, more_scripts=[second])
        s = LiveSession(t, reconnect_backoff_secs=(0.0,))
        await _collect(s)
        assert s.usage_seconds == 32.0 and s.usage_confirmed is False
        summary = LiveSessionSummary.from_session(s)
        assert summary.reconnects == 1 and summary.usage_confirmed is False
        assert summary.est_usd == round(32 / 60 * 0.05, 4)

    def test_history_items_are_bounded_from_the_tail(self):
        s = LiveSession(FakeLiveTransport([]), reconnect_attempts=0)
        for i in range(100):
            s._transcript.append(TranscriptEntry(role="user" if i % 2 == 0 else "assistant", text=f"line {i}"))
        items = s.history_items(max_items=10)
        assert len(items) == 10 and items[-1]["content"][0]["text"] == "line 99"
        items = s.history_items(max_items=10, max_chars=10)
        assert [i["content"][0]["text"] for i in items] == ["line 99"]
        assert s.history_items(max_chars=0) == s.history_items(max_items=0) == []

    async def test_oversize_newest_row_keeps_its_tail_even_while_reopened(self):
        t = FakeLiveTransport([])
        s = LiveSession(t)
        await s._dispatch(user(" earlier", 0, 500))
        await s._dispatch(agent_tx(" an especially long answer", 900, 2200))
        await s._close_row("assistant")
        assert s.history_items(max_chars=6)[0]["content"][0]["text"] == "answer"
        await s._dispatch(agent_tx(" ending", 2200, 2400))
        assert s.history_items(max_chars=6) == [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ending"}]}
        ]
        await s._close_row("assistant")

    def test_default_row_gap(self):
        assert LiveSession(FakeLiveTransport([]), reconnect_attempts=0).row_gap_ms == 800


class FakeRecorder:
    """Stand-in for CallRecorder: records the feed, captures the manifest."""

    def __init__(self, path: str = "/tmp/rec/abc.mp3"):
        from pathlib import Path

        self.audio_path = Path(path)
        self.layout = "mixed"
        self.sample_rate = 24_000
        self.bitrate_kbps = 32
        self.duration_secs = 1.5
        self.meta = {"org_id": "o1"}
        self.mic = b""
        self.agent = b""
        self.manifest: dict | None = None
        self.saved: list = []
        self.retargeted: list = []
        self.on_saved = self._on_saved

    def add_mic(self, chunk: bytes) -> None:
        self.mic += chunk

    def add_agent(self, chunk: bytes) -> None:
        self.agent += chunk

    def retarget(self, path) -> None:
        self.retargeted.append(path)
        self.audio_path = path

    def close(self, manifest=None):
        from timbal.voice.recording import RecordingResult

        self.manifest = manifest
        return RecordingResult(audio_path=self.audio_path, manifest_path=None, duration_secs=1.5)

    async def _on_saved(self, result) -> None:
        self.saved.append(result)


class TestRecordingAndSessionRun:
    async def test_recorder_fed_both_directions_and_manifest_written(self):
        script = [audio(SILENCE), audio(SPEECH), agent_tx(" Hello", 1000, 1400), CLOSED]
        rec = FakeRecorder()
        s = LiveSession(FakeLiveTransport(script), recorder=rec, session_id="abc", session_run=False)
        await _collect(s)
        # Mic drives the clock (3 silence frames from _mic); agent gets *every*
        # frame, zeros included — the output stream is the timeline.
        assert rec.mic == SILENCE * 3
        assert rec.agent == SILENCE + SPEECH
        m = rec.manifest
        assert m is not None and m["session_id"] == "abc"
        assert m["meta"]["pipeline"] == "live" and m["meta"]["live_session_id"] == "live_test"
        assert m["meta"]["usage_seconds"] == 20.0 and m["meta"]["est_usd"] == round(20 / 60 * 0.05, 4)
        assert [(e["role"], e["text"]) for e in m["transcript"]] == [("assistant", "Hello")]
        # Session-clock start of the row, not the wall clock of its close.
        assert m["transcript"][0]["offset_ms"] == 1000
        assert len(rec.saved) == 1 and rec.saved[0].audio_path.name == "abc.mp3"

    def test_session_id_setter_retargets_recorder(self):
        rec = FakeRecorder()
        s = LiveSession(FakeLiveTransport([]), recorder=rec, session_id="abc", reconnect_attempts=0)
        s.session_id = "call-42"
        assert s.session_id == "call-42" and rec.audio_path.name == "call-42.mp3"
        with pytest.raises(ValueError):
            s.session_id = "bad id!"

    async def test_session_run_carries_voice_seconds_and_summary(self):
        from timbal.state.tracing.providers import InMemoryTracingProvider

        script = [
            user(" Hi", 1000, 1200),
            {"type": "session.usage.updated", "usage": {"seconds": 13.0}},
            CLOSED,
        ]
        rec = FakeRecorder()
        s = LiveSession(FakeLiveTransport(script), recorder=rec, parent_run_id=None)
        await _collect(s)
        assert s.session_run_id is not None
        trace = InMemoryTracingProvider._storage[s.session_run_id]
        root = trace.get(trace._root_call_id)
        assert root.path == "voice_live_session"
        assert root.usage["openai/gpt-live-1.2:seconds"] == 20
        summary = root.metadata["voice_live_session"]
        assert summary["session_id"] == s.session_id and summary["live_session_id"] == "live_test"
        assert summary["usage_seconds"] == 20.0 and summary["recording"]["file"] == rec.audio_path.name
        assert [e["text"] for e in summary["transcript"]] == ["Hi"]
        # The run spans the call, not the millisecond it took to persist it.
        assert root.t0 == int(s.started_at * 1000) and root.t1 >= root.t0
        # Manifest names the run; the run names the recording.
        assert rec.manifest["meta"]["session_run_id"] == s.session_run_id

    async def test_session_run_chains_behind_last_delegation(self):
        from timbal.state.tracing.providers import InMemoryTracingProvider

        script = [
            user(" Book it", 1000, 1400),
            delegation("d1", 1400),
            "<wait:commentary>",
            CLOSED,
        ]
        agent = Agent(name="backend", model=TestModel(responses=["Booked."]), tools=[])
        s = LiveSession(FakeLiveTransport(script), agent, parent_run_id="run_prev")
        await _collect(s)
        deleg_run = s.delegations["d1"]["run_id"]
        assert deleg_run and s.last_run_id == deleg_run
        # Both the delegation run and the session run are persisted; the
        # delegation run chains to the call's parent, the session run to it.
        assert deleg_run in InMemoryTracingProvider._storage
        trace = InMemoryTracingProvider._storage[s.session_run_id]
        root = trace.get(trace._root_call_id)
        assert root.path == "voice_live_session"
        summary = root.metadata["voice_live_session"]
        assert summary["parent_run_id"] == "run_prev" and summary["last_run_id"] == deleg_run
        assert summary["delegations"]["d1"]["run_id"] == deleg_run

    async def test_session_run_can_be_disabled(self):
        s = LiveSession(FakeLiveTransport([CLOSED]), session_run=False)
        await _collect(s)
        assert s.session_run_id is None


class TestClientConfig:
    def test_session_config_pcm_default(self):
        c = OpenAILiveClient(api_key="k", instructions="Be terse.")
        cfg = c.session_config()
        assert cfg == {
            "model": "gpt-live-1.2",
            "audio": {"format": {"type": "audio/pcm", "rate": 24000}, "output": {"voice": "marin"}},
            "instructions": "Be terse.",
            "delegation": {"type": "client"},
        }

    def test_session_config_telephony_and_responses(self):
        c = OpenAILiveClient(
            api_key="k",
            encoding="mulaw",
            sample_rate=8000,
            voice="vesper",
            delegation={"type": "responses", "responses": {"model": "gpt-5.6-luna", "tools": [{"type": "web_search"}]}},
            input=[{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
            extra={"store": True},
        )
        cfg = c.session_config()
        assert cfg["audio"]["format"] == {"type": "audio/pcmu", "rate": 8000}
        assert cfg["delegation"]["type"] == "responses"
        assert cfg["input"][0]["role"] == "user" and cfg["store"] is True

    def test_a_saved_voice_is_sent_by_id(self):
        """Seen on gpt-live-1.2: a saved voice's id as a plain string is refused, "Session access denied"."""

        def output(voice):
            return OpenAILiveClient(api_key="k", voice=voice).session_config()["audio"]["output"]

        assert output("voice_6b296cba3480") == {"voice": {"id": "voice_6b296cba3480"}}
        assert output({"id": "voice_6b296cba3480"}) == {"voice": {"id": "voice_6b296cba3480"}}  # the API's own form
        assert output("senda") == {"voice": "senda"}  # a built-in voice stays a name

    def test_bad_pcm_rate_rejected(self):
        with pytest.raises(ValueError):
            OpenAILiveClient(api_key="k", sample_rate=44100).session_config()

    def test_missing_api_key(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        from timbal.voice.openai_live import _resolve_api_key

        with pytest.raises(ValueError):
            _resolve_api_key(None)

    async def test_connect_401_names_the_api_key(self, monkeypatch):
        from unittest.mock import AsyncMock, patch

        from websockets.datastructures import Headers
        from websockets.exceptions import InvalidStatus
        from websockets.http11 import Response

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        rejection = InvalidStatus(Response(401, "Unauthorized", Headers()))
        with patch("websockets.asyncio.client.connect", AsyncMock(side_effect=rejection)):
            with pytest.raises(ConnectionError, match="OPENAI_API_KEY"):
                await OpenAILiveClient().connect()

    def test_split_for_append(self):
        assert split_for_append("") == []
        assert split_for_append("short") == ["short"]
        chunks = split_for_append("A. " * 800, max_chars=100)
        assert all(len(c) <= 100 for c in chunks) and "".join(c.replace(" ", "") for c in chunks) == "A." * 800
        assert split_for_append("x" * 250, max_chars=100) == ["x" * 100, "x" * 100, "x" * 50]


class _SeedingTransport(FakeLiveTransport):
    """A transport that can carry startup history, like :class:`OpenAILiveClient`."""

    def __init__(self, script, **kw):
        super().__init__(script, **kw)
        self.startup_input: list[dict] = []

    def add_startup_input(self, items):
        assert not self.connected
        self.startup_input = [*items, *self.startup_input]
        return True


class TestOverlappingSpeech:
    """Both speakers talk at once: fragments arrive interleaved, the session clock says who said what."""

    # The caller adds to their request while the assistant says it is checking.
    OVERLAP = [
        user(" Dime el estado", 1000, 1600),
        user(" de mi pedido mil dos", 1600, 2600),
        delegation("d1", 2700),
        agent_tx(" A ver, un moment", 2900, 3500),
        user(" Y", 3300, 3400),
        agent_tx("ito,", 3500, 3700),
        user(" ya que estás,", 3400, 3900),
        agent_tx(" ahora lo miro.", 3700, 4300),
        user(" dime el horario", 3900, 4600),
    ]

    async def test_prompt_has_one_line_per_speaker_row_not_per_arrival(self):
        t = FakeLiveTransport([*self.OVERLAP, "<hold>", CLOSED])
        s = LiveSession(t, on_delegation=None, delegation_settle_ms=0)
        s._last_delegation_fragment_idx = 2  # what the first delegation's prompt already held

        async def drive():
            async for ev in s.run(_mic()):
                if isinstance(ev, TranscriptPartial) and ev.text.endswith("horario"):
                    rows = s.transcript_since_last_delegation()
                    prompt = default_delegation_prompt(s, "d2")
                    t.release()
                    return rows, prompt

        rows, prompt = await asyncio.wait_for(drive(), 5)
        assert [(r.role, r.delta) for r in rows] == [
            ("assistant", "A ver, un momentito, ahora lo miro."),
            ("user", "Y ya que estás, dime el horario"),
        ]
        assert (
            "assistant: A ver, un momentito, ahora lo miro.\nuser (speaking over the other): Y ya que estás," in prompt
        )
        # Never the arrival order, which cut both sentences in pieces.
        assert "un moment\n" not in prompt and "user: Y\n" not in prompt

    async def test_an_assistant_row_the_previous_prompt_cut_is_whole_in_the_next(self):
        """Seen on gpt-live-1.2: one prompt ended "assistant: Un moment", the next began "assistant: ito, que"."""
        prompts: list[str] = []

        async def backend(_s, _d, prompt):
            prompts.append(prompt)
            return "ok"

        script = [
            user(" ¿Cómo va el pedido mil dos?", 1000, 2600),
            agent_tx(" Un moment", 2800, 3200),  # all of its sentence that had arrived when d1 was cut
            delegation("d1", 2700),
            "<wait:commentary>",
            agent_tx("ito, que lo compruebo.", 3200, 4200),
            user(" ¿Y el mil tres?", 6000, 7000),
            delegation("d2", 7100),
            "<wait:commentary>",
            CLOSED,
        ]
        await _collect(LiveSession(FakeLiveTransport(script), on_delegation=backend, delegation_settle_ms=0))
        assert prompts[0].endswith("user: ¿Cómo va el pedido mil dos?\nassistant: Un moment")
        # Whole, and the caller's earlier request is not given again.
        assert prompts[1].endswith("\n\nassistant: Un momentito, que lo compruebo.\nuser: ¿Y el mil tres?")

    async def test_an_assistant_row_that_ended_before_the_cut_is_not_given_again(self):
        t = FakeLiveTransport(
            [
                agent_tx(" Hola, ¿en qué te ayudo?", 500, 1500),
                user(" ¿Cómo va el pedido mil dos?", 2000, 3600),
                agent_tx(" Ahora lo miro.", 4700, 5500),  # more than a row gap after the greeting
                "<hold>",
                CLOSED,
            ]
        )
        s = LiveSession(t, on_delegation=None)
        s._last_delegation_fragment_idx = 2

        async def drive():
            async for ev in s.run(_mic()):
                if isinstance(ev, AgentTextDelta) and ev.text.endswith("miro."):
                    rows = s.transcript_since_last_delegation()
                    t.release()
                    return rows

        rows = await asyncio.wait_for(drive(), 5)
        assert [(r.role, r.delta) for r in rows] == [("assistant", "Ahora lo miro.")]

    async def test_transcript_is_kept_in_the_order_the_rows_began(self):
        """A reply spoken over a long sentence closes first: it was stored before the sentence it answers."""
        script = [
            user(" Calle Lozoya,", 40000, 40800),
            agent_tx(" Calle Lozoya.", 40300, 40700),
            user(" número diecisiete", 40800, 41600),  # starts after the reply ended: the reply's row closes
            "<hold>",
            CLOSED,
        ]
        t = FakeLiveTransport(script)
        s = LiveSession(t, on_delegation=None)
        seed: list[dict] = []

        async def drive():
            async for ev in s.run(_mic()):
                if isinstance(ev, AgentTextDone):
                    # The reply is stored, the sentence it was spoken over is still open.
                    seed.extend(s.history_items())
                    t.release()

        await asyncio.wait_for(drive(), 5)
        assert [(e.role, e.text) for e in s.transcript] == [
            ("user", "Calle Lozoya, número diecisiete"),
            ("assistant", "Calle Lozoya."),
        ]
        assert [e.timestamp for e in s.transcript] == sorted(e.timestamp for e in s.transcript)
        # A reconnect seeded right then lists the open sentence where it began, too.
        assert [i["role"] for i in seed] == ["user", "assistant"]

    def test_default_prompt_tells_the_backend_to_state_only_what_it_has(self):
        """The reply is spoken to a person as fact. Measured with the demo's backend model: without
        these sentences it "noted" an order it had no tool to place and quoted a total for it."""
        s = LiveSession(FakeLiveTransport([CLOSED]), on_delegation=None)
        s._fragments.append(
            openai_live.TranscriptFragment(role="user", delta=" Quiero hacer un pedido", start_ms=1000, end_ms=2000)
        )
        prompt = default_delegation_prompt(s, "d1")
        rule, _, transcript = prompt.partition("\n\n")
        assert transcript == "user: Quiero hacer un pedido"
        assert "state only what a tool returned or your instructions say" in rule
        assert "say that something was done only when a tool call did it" in rule
        assert "you were not given is a guess: leave it out" in rule
        assert "do not ask for details toward something you cannot do" in rule
        # Asking for what a request it can serve is missing stays: the rule is not a refusal of every gap.
        assert "If a required detail is missing, state exactly what to ask for." in rule

    async def test_a_mark_that_heads_the_next_fragment_gets_its_space_back(self):
        """Seen on gpt-live-1.2: "Hola" / " ," / "quería" read "Hola ,quería" in the transcript."""
        t = FakeLiveTransport(
            [user(" Hola", 1000, 1200), user(" ,", 1200, 1400), user("quería el pedido", 1400, 2200), "<hold>", CLOSED]
        )
        s = LiveSession(t, on_delegation=None)

        async def drive():
            async for ev in s.run(_mic()):
                if isinstance(ev, TranscriptPartial) and ev.text.endswith("pedido"):
                    t.release()
                    return ev.text, default_delegation_prompt(s, "d1")

        partial, prompt = await asyncio.wait_for(drive(), 5)
        assert partial == "Hola, quería el pedido"
        assert "user: Hola, quería el pedido" in prompt
        assert openai_live._tidy_row_text("Vale ,¿y mañana ?") == "Vale, ¿y mañana?"
        assert openai_live._tidy_row_text("sube un 1 .5 por ciento") == "sube un 1.5 por ciento"

    async def test_rows_of_different_generations_never_merge(self):
        s = LiveSession(FakeLiveTransport([CLOSED]), on_delegation=None)
        frag = openai_live.TranscriptFragment
        rows = s._timeline_rows(
            [
                frag(role="user", delta=" before the drop", start_ms=9000, end_ms=9800, generation=0),
                frag(role="user", delta=" after it", start_ms=100, end_ms=700, generation=1),
            ]
        )
        assert [r.delta for r in rows] == ["before the drop", "after it"]

    async def test_end_of_the_request_arriving_late_does_not_make_its_answer_stale(self):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "Order 1002 ships tomorrow."

        script = [
            user(" Where is my order", 1000, 1900),
            delegation("d1", 2000),  # GPT-Live delegates mid-sentence; transcripts trail the audio
            0.05,
            user(" one thousand and two?", 1900, 2800),
            0.05,
            "<release>",
            "<wait:commentary>",
            CLOSED,
        ]
        t = _ReleasingTransport(script, gate)
        events = await _collect(LiveSession(t, on_delegation=slow, delegation_settle_ms=0))
        assert [c["content"] for c in t.commands("session.commentary.append")] == ["Order 1002 ships tomorrow."]
        res = [e for e in events if isinstance(e, DelegationResult)][0]
        assert res.stale is False and res.spoken is True

    async def test_request_spoken_before_the_delegation_but_transcribed_after_is_not_stale(self):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "Open until eight."

        # Nothing of the caller had arrived when the delegation did: its offset is the mark.
        script = [
            delegation("d1", 2000),
            0.05,
            user(" What time do you close?", 1000, 1900),
            0.05,
            "<release>",
            "<wait:commentary>",
            CLOSED,
        ]
        t = _ReleasingTransport(script, gate)
        events = await _collect(LiveSession(t, on_delegation=slow, delegation_settle_ms=0))
        res = [e for e in events if isinstance(e, DelegationResult)][0]
        assert res.stale is False and res.spoken is True

    async def test_new_request_after_a_pause_still_makes_it_stale(self):
        gate = asyncio.Event()

        async def slow(_s, _d, _p):
            await gate.wait()
            return "Order 1002 ships tomorrow."

        script = [
            user(" Where is my order", 1000, 1900),
            delegation("d1", 2000),
            0.05,
            user(" one thousand and two?", 1900, 2800),
            user(" Actually cancel it, I want a refund", 4200, 6000),
            0.05,
            "<release>",
            "<wait:append>",
            CLOSED,
        ]
        t = _ReleasingTransport(script, gate)
        events = await _collect(LiveSession(t, on_delegation=slow, delegation_settle_ms=0))
        res = [e for e in events if isinstance(e, DelegationResult)][0]
        assert res.stale is True and res.spoken is False
        note = t.commands("session.thinking.append")[0]["content"]
        # Only what is new: the rest of the request itself is not "since".
        assert "Actually cancel it" in note and "one thousand and two" not in note


class TestSettle:
    async def test_prompt_waits_for_the_sentence_being_transcribed(self):
        prompts: list[str] = []

        async def backend(_s, _d, prompt):
            prompts.append(prompt)
            return "ok"

        script = [
            user(" Where is my order", 1000, 1900),
            delegation("d1", 2000),
            0.1,
            user(" one thousand and two?", 1900, 2800),
            "<wait:commentary>",
            CLOSED,
        ]
        t = FakeLiveTransport(script)
        s = LiveSession(t, on_delegation=backend, delegation_settle_ms=600)
        await _collect(s)
        assert "user: Where is my order one thousand and two?" in prompts[0]
        assert 250 <= s.delegations["d1"]["settled_ms"] <= 600

    async def test_no_wait_when_the_caller_has_been_quiet(self):
        script = [user(" Where is my order?", 1000, 1900), 0.2, delegation("d1", 4000), "<wait:commentary>", CLOSED]
        t = FakeLiveTransport(script)
        s = LiveSession(t, on_delegation=lambda *_: _answer("ok"), delegation_settle_ms=150)
        await _collect(s)
        assert "settled_ms" not in s.delegations["d1"]

    async def test_wait_is_bounded_while_the_caller_keeps_talking(self):
        script = [
            user(" and", 1000, 1200),
            delegation("d1", 1200),
            *[x for i in range(12) for x in (0.05, user(" and", 1200 + i * 200, 1400 + i * 200))],
            "<wait:commentary>",
            CLOSED,
        ]
        t = FakeLiveTransport(script)
        s = LiveSession(t, on_delegation=lambda *_: _answer("ok"), delegation_settle_ms=200)
        await _collect(s)
        assert 200 <= s.delegations["d1"]["settled_ms"] < 400


async def _answer(text: str) -> str:
    return text


class TestToolStatus:
    async def test_one_status_per_tool_call(self):
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message

        def lookup(city: str) -> str:
            """Look up weather."""
            return f"sunny in {city}"

        def call(call_id: str, city: str) -> Message:
            return Message(
                role="assistant",
                content=[ToolUseContent(id=call_id, name="lookup", input={"city": city})],
                stop_reason="tool_use",
            )

        model = TestModel(responses=[call("c1", "BCN"), call("c2", "MAD"), "Sunny in both."])
        agent = Agent(name="backend", model=model, tools=[lookup])
        script = [user(" weather", 1000, 1400), 0.3, delegation("d1", 1400), "<wait:commentary>", CLOSED]
        t = FakeLiveTransport(script)
        events = await _collect(LiveSession(t, agent, delegation_settle_ms=0))
        statuses = [e.text for e in events if isinstance(e, AgentStatus)]
        # Two calls of the same tool, each shown once (a call used to show twice:
        # its ToolUse delta and the tool's own start).
        assert statuses == ["Calling lookup…", "Calling lookup…"]


class TestGreeting:
    async def test_opener_rides_session_start_when_the_transport_takes_history(self):
        t = _SeedingTransport(["<hold>", CLOSED])
        s = LiveSession(t, on_delegation=None, greeting="Speak Spanish. Greet the caller.")

        async def drive():
            async for ev in s.run(_mic()):
                if isinstance(ev, SessionStarted):
                    await asyncio.sleep(0.05)
                    t.release()

        await asyncio.wait_for(drive(), 5)
        assert t.startup_input == [
            {
                "type": "message",
                "role": "developer",
                "content": [
                    {"type": "input_text", "text": "Speak Spanish. Greet the caller. Begin now, then pause and listen."}
                ],
            }
        ]
        # Not said a second time after the start.
        assert not t.commands("session.instructions.append") and not t.commands("session.commentary.append")

    async def test_silent_model_is_nudged_once(self, monkeypatch):
        monkeypatch.setattr(openai_live, "_GREETING_NUDGE_SECS", 0.05)
        t = _SeedingTransport(["<wait:commentary>", CLOSED])
        await _collect(LiveSession(t, on_delegation=None, greeting="Greet the caller."))
        assert [e["content"] for e in t.commands("session.instructions.append")] == ["Greet the caller."]
        assert len(t.commands("session.commentary.append")) == 1

    async def test_no_nudge_once_the_model_speaks(self, monkeypatch):
        monkeypatch.setattr(openai_live, "_GREETING_NUDGE_SECS", 0.05)
        t = _SeedingTransport([audio(SPEECH), agent_tx(" Hola, buenas.", 100, 900), 0.2, CLOSED])
        await _collect(LiveSession(t, on_delegation=None, greeting="Greet the caller."))
        assert not t.commands("session.instructions.append")

    async def test_transport_without_startup_history_greets_after_the_start(self):
        t = FakeLiveTransport(["<wait:commentary>", CLOSED])
        await _collect(LiveSession(t, on_delegation=None, greeting="Greet the caller."))
        assert [e["type"] for e in t.sent[:2]] == ["session.instructions.append", "session.commentary.append"]


class TestCallIntegration:
    """What main's voice stack gives every call: the ambient session, the per-turn prompt, hangup, transfer."""

    async def test_session_is_ambient_for_the_backend_run(self):
        from timbal.types.content import ToolUseContent
        from timbal.types.message import Message
        from timbal.voice import current_voice_session
        from timbal.voice.call import call_context

        seen: dict = {}

        def whoami() -> str:
            """Who is calling."""
            seen["session"] = current_voice_session()
            seen["call"] = call_context()
            return "ok"

        model = TestModel(
            responses=[
                Message(
                    role="assistant", content=[ToolUseContent(id="c1", name="whoami", input={})], stop_reason="tool_use"
                ),
                "Done.",
            ]
        )
        agent = Agent(name="backend", model=model, tools=[whoami])
        t = FakeLiveTransport([user(" who am I", 1000, 1400), 0.3, delegation("d1", 1400), "<wait:commentary>", CLOSED])
        s = LiveSession(t, agent, call_context={"user_number": "+34600111222"}, delegation_settle_ms=0)
        await _collect(s)
        assert seen["session"] is s
        assert seen["call"]["user_number"] == "+34600111222"
        assert current_voice_session() is None

    async def test_prompt_for_turn_adds_call_facts_and_reply_language(self):
        s = LiveSession(
            FakeLiveTransport([CLOSED]),
            on_delegation=None,
            call_context={"user_number": "+34600111222", "token": "secret"},
            prompt_call_context_keys=["user_number"],
            reply_language="es-ES",
        )
        prompt = s.prompt_for_turn("You are the Café Norte backend.")
        assert prompt.static == "You are the Café Norte backend."
        assert "user_number: +34600111222" in prompt.dynamic and "secret" not in prompt.dynamic
        assert "Reply in Spanish (es-ES)." in prompt.dynamic
        assert "relays what you answer" in prompt.dynamic

    async def test_tapped_answer_runs_the_backend_outside_any_delegation(self):
        agent = Agent(name="backend", model=TestModel(handler=lambda m: f"Got: {m[-1].collect_text()}"), tools=[])
        t = FakeLiveTransport(["<wait:commentary>", CLOSED])
        s = LiveSession(t, agent)
        accepted: list[bool] = []

        async def drive():
            async for ev in s.run(_mic()):
                if isinstance(ev, SessionStarted):
                    accepted.append(await s.submit_user_text("  Option B ", interaction_id="i1"))
                    accepted.append(await s.submit_user_text("   "))

        await asyncio.wait_for(drive(), 5)
        assert accepted == [True, False]
        comm = t.commands("session.commentary.append")
        # GPT-Live never created this delegation: nothing on the wire is keyed by one.
        assert [(c["content"], c["delegation_id"]) for c in comm] == [("Got: Option B", None)]
        assert t.commands("session.thinking.append")[0]["content"] == "The caller answered in the app: Option B"

    async def test_tap_does_not_consume_unseen_speech(self):
        async def backend(_session, _did, _prompt):
            return "Got it."

        t = FakeLiveTransport(
            [user(" ship tomorrow", 100, 800), "<wait:commentary>", delegation("d1", 900), "<wait:commentary>", CLOSED]
        )
        s = LiveSession(t, on_delegation=backend, delegation_settle_ms=0)

        async def drive():
            async for ev in s.run(_mic()):
                if isinstance(ev, TranscriptPartial):
                    assert await s.submit_user_text("Option B")

        await asyncio.wait_for(drive(), 5)
        assert s.delegations["app_answer_1"]["prompt"] == "Option B"
        assert "user: ship tomorrow" in s.delegations["d1"]["prompt"]

    async def test_end_call_hangs_up_after_the_goodbye(self, monkeypatch):
        monkeypatch.setattr(openai_live, "_GOODBYE_QUIET_SECS", 0.05)
        from timbal.voice import current_voice_session

        async def backend(session, _d, _p):
            session.end_call()
            return "Say goodbye."

        script = [
            user(" that's all, bye", 1000, 1800),
            0.3,
            delegation("d1", 1800),
            "<wait:commentary>",
            audio(SPEECH),
            agent_tx(" Goodbye!", 3000, 3600),
            "<hold>",
        ]
        t = FakeLiveTransport(script, end_after=False)
        s = LiveSession(t, on_delegation=backend, delegation_settle_ms=0)
        events = await _collect(s)
        assert isinstance(events[-1], SessionEnded)
        # The goodbye was heard before the line dropped.
        assert [e.text for e in events if isinstance(e, AgentTextDone)] == ["Goodbye!"]
        assert current_voice_session() is None

    async def test_end_call_is_dropped_when_the_caller_asks_for_more(self, monkeypatch):
        monkeypatch.setattr(openai_live, "_GOODBYE_QUIET_SECS", 0.05)
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0.3)
        calls = 0

        async def backend(session, _d, _p):
            nonlocal calls
            calls += 1
            if calls == 1:
                session.end_call()
            return f"answer {calls}"

        script = [
            user(" bye", 1000, 1400),
            0.3,
            delegation("d1", 1400),
            "<wait:commentary>",
            user(" wait, one more thing", 3000, 3800),
            delegation("d2", 3800),
            0.6,
            CLOSED,
        ]
        t = FakeLiveTransport(script)
        s = LiveSession(t, on_delegation=backend, delegation_settle_ms=0)
        events = await _collect(s)
        assert [e.text for e in events if isinstance(e, DelegationResult)] == ["answer 1", "answer 2"]
        assert s.close_reason == "close_requested"  # the script's own close, not the hangup

    @pytest.mark.parametrize(
        "response, start, expected",
        [
            ("Wait, don't transfer me!", 3100, "cancelled"),
            ("Okay, thanks", 3100, "transferred"),
            ("in the billing department", 500, "transferred"),
            ("from billing", 850, "transferred"),
            ("del departamento de ventas", 900, "transferred"),
            ("del departament de vendes", 900, "transferred"),
            (", no robot", 550, "transferred"),
            (", no un robot", 550, "transferred"),
            (", don't use the automated line", 550, "transferred"),
            (" to cancel my booking", 550, "transferred"),
            ("No.", 550, "cancelled"),
            ("Cancel the transfer.", 650, "cancelled"),
            ("Hold on a second", 700, "cancelled"),
            ("Cancel it", 800, "cancelled"),
            ("Don't do that", 650, "cancelled"),
            ("No thanks", 550, "cancelled"),
            ("No me lo pases", 760, "cancelled"),
            ("No, gràcies", 650, "cancelled"),
            ("Cancel my order", 550, "transferred"),
            ("Cancel that booking", 550, "transferred"),
            ("No automated line", 550, "transferred"),
            ("No please transfer me", 600, "transferred"),
            ("No, please transfer me", 600, "transferred"),
            ("No, no robot", 600, "transferred"),
            ("No, don't use the automated line", 600, "transferred"),
            ("I don't want that robot", 600, "transferred"),
            ("I don't want it automated", 600, "transferred"),
            ("No, I don't want that robot", 600, "transferred"),
            ("No, I don't want the transfer", 600, "cancelled"),
            ("I don't want to be transferred", 600, "cancelled"),
            ("No, no quiero que me transfieras", 600, "cancelled"),
            ("No, no vull que em passis", 600, "cancelled"),
            ("No, don't transfer me to sales", 600, "cancelled"),
            ("No me pases con ventas", 600, "cancelled"),
            ("No em passis amb vendes", 600, "cancelled"),
            ("No, I don't want that", 600, "cancelled"),
            ("No, no", 600, "cancelled"),
            ("No, no thanks", 600, "cancelled"),
            ("Okay, no", 600, "cancelled"),
            ("Vale, no gracias", 600, "cancelled"),
            ("D'acord, no, gràcies", 600, "cancelled"),
            ("No no", 600, "cancelled"),
            ("Okay no", 600, "cancelled"),
            ("Vale no gracias", 600, "cancelled"),
            ("D'acord no gràcies", 600, "cancelled"),
            ("No no robot", 600, "transferred"),
            ("Okay no automated line", 600, "transferred"),
            ("Tell them I said no", 600, "transferred"),
            ("Don't transfer the call", 600, "cancelled"),
            ("Don't transfer us", 600, "cancelled"),
            ("Don't connect the call", 600, "cancelled"),
            ("Don't send me to billing", 600, "cancelled"),
            ("Please don't put us through to sales", 600, "cancelled"),
            ("Don't transfer my money", 600, "transferred"),
            ("Don't send me any emails", 600, "transferred"),
            ("No, no automated line please", 600, "transferred"),
            ("No, don't", 600, "cancelled"),
            ("No, don't transfer me", 600, "cancelled"),
            ("No, please don't transfer me", 600, "cancelled"),
            ("No, please transfer me. Wait, don't!", 600, "cancelled"),
            ("No I don't want that", 600, "cancelled"),
            ("No, mejor no", 600, "cancelled"),
            ("No, no ho vull", 600, "cancelled"),
            ("No, por favor pásame con una persona", 600, "transferred"),
            ("No, si us plau passa'm amb algú", 600, "transferred"),
            ("No por favor pásame con una persona", 600, "transferred"),
            ("No si us plau passa'm amb algú", 600, "transferred"),
            ("Stop!", 1000, "cancelled"),
            ("¡Espera!", 1000, "cancelled"),
            ("Espera, no em passis la trucada.", 1000, "cancelled"),
            ("Don't transfer me!", 1000, "cancelled"),
            ("No me pases con nadie.", 1000, "cancelled"),
            ("No em passis la trucada.", 1000, "cancelled"),
        ],
    )
    async def test_caller_can_object_without_another_delegation(self, monkeypatch, response, start, expected):
        monkeypatch.setattr(openai_live, "_TRANSFER_CONFIRM_SECS", 0.1)
        dialled = []

        async def transferer(to):
            dialled.append(to)

        async def backend(session, _did, _prompt):
            nonlocal outcome
            outcome = session.transfer_call("operator")
            return "Putting you through."

        outcome = None
        t = FakeLiveTransport(
            [
                user("A person please", 100, 500),
                delegation("d", 500),
                "<wait:commentary>",
                agent_tx("Putting you through.", 700, 1600),
                user(response, start, start + 800),
            ],
            end_after=False,
        )
        s = LiveSession(t, on_delegation=backend, delegation_settle_ms=0, stale_policy="speak")
        s.call_transferer = transferer
        async with asyncio.timeout(5):
            async for event in s.run(_mic()):
                if isinstance(event, TranscriptPartial) and response in event.text:
                    # The complete objection arrived during the announcement.
                    s._user_fragment_at = time.monotonic() - 2
                    monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0)
                    assert await outcome == expected
                    assert s.closed == (expected == "transferred")
                    await s.close()
        assert outcome.result() == expected
        assert dialled == (["operator"] if expected == "transferred" else [])

        # A complete refusal, destination or automation qualifier needs no
        # follow-up. Only the unfinished repeated "no" prompts in this table.
        questions = [e for e in t.commands("session.commentary.append") if e["delegation_id"] is None]
        assert len(questions) == int(response in {"No, no", "No no"})

    @pytest.mark.parametrize(
        "prefix, tail, expected",
        [
            ("No, no", " robot", "transferred"),
            ("No, no", " please transfer me", "transferred"),
            ("No, no", " thanks", "cancelled"),
            ("No me", " pases con ventas", "cancelled"),
            ("No em", " passis amb vendes", "cancelled"),
        ],
    )
    @pytest.mark.parametrize("agent_closes_row", [False, True])
    async def test_transfer_waits_for_caller_fragments(self, monkeypatch, prefix, tail, expected, agent_closes_row):
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0)
        dialled = []

        async def transferer(to):
            dialled.append(to)

        s = LiveSession(FakeLiveTransport([]))
        s.call_transferer = transferer
        async with asyncio.timeout(3):
            try:
                await s._dispatch(user("A person", 100, 500))
                outcome = s.transfer_call("operator")
                await s._dispatch(user(prefix, 550, 850))
                if agent_closes_row:
                    await s._dispatch(agent_tx("One moment", 900, 1600))
                    assert s._rows["user"] is None
                # The prefix has outlived prompt settling but the same caller
                # row can still be extended, even after the agent started.
                s._user_fragment_at = time.monotonic() - 0.65
                await asyncio.sleep(0)
                assert not outcome.done() and not dialled
                await s._dispatch(user(tail, 850, 1300))
                s._user_fragment_at = time.monotonic() - 2
                assert await outcome == expected
                assert dialled == (["operator"] if expected == "transferred" else [])
            finally:
                await s.close()
                await s._close_row("assistant")
                await s._close_row("user")

    @pytest.mark.parametrize(
        "language, prefix, question, yes, no, correction",
        [
            (
                "en-US",
                "No, no",
                "Do you still want me to transfer your call?",
                "Yes, please.",
                "No.",
                "Yes, but to sales",
            ),
            (
                "es-ES",
                "No me",
                "¿Quieres que te pase la llamada?",
                "Sí, por favor.",
                "No, gracias.",
                "Sí, pero a ventas",
            ),
            ("ca-ES", "No em", "Vols que et passi la trucada?", "Sí, si us plau.", "No, gràcies.", "Sí, però a vendes"),
        ],
    )
    @pytest.mark.parametrize("reply", ["yes", "no", "correction", "silence"])
    async def test_conditional_transfer_confirmation(
        self, monkeypatch, language, prefix, question, yes, no, correction, reply
    ):
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0)
        if reply == "silence":
            monkeypatch.setattr(openai_live, "_TRANSFER_CONFIRM_SECS", 0.1)
        dialled = []

        async def transferer(to):
            dialled.append(to)

        t = FakeLiveTransport([])
        s = LiveSession(t, reply_language=language)
        s.call_transferer = transferer
        async with asyncio.timeout(3):
            try:
                await s._dispatch(user("Operator", 100, 500))
                outcome = s.transfer_call("sip:private@example.invalid")
                await s._dispatch(user(prefix, 550, 850))
                # Simulate the missing word arriving beyond the row timer.
                s._user_fragment_at = time.monotonic() - 1.6
                await asyncio.sleep(0)
                assert not outcome.done() and not dialled
                await t._commentary.wait()
                assert [e["content"] for e in t.commands("session.commentary.append")] == [question]
                await s._dispatch(agent_tx(question, 2500, 4100))
                # Late consent from before the question must never dial, even on silence.
                await s._dispatch(user(yes, 900, 1200))
                s._user_fragment_at = time.monotonic() - 2
                if reply != "silence":
                    answer = {"yes": yes, "no": no, "correction": correction}[reply]
                    await s._dispatch(user(answer, 4400, 5100))
                    s._user_fragment_at = time.monotonic() - 2
                assert await outcome == ("transferred" if reply == "yes" else "cancelled")
                assert dialled == (["sip:private@example.invalid"] if reply == "yes" else [])
                assert s.closed == (reply == "yes")
                assert len(t.commands("session.commentary.append")) == 1
            finally:
                await s.close()
                await s._close_row("assistant")
                await s._close_row("user")

    @pytest.mark.parametrize(
        "scenario",
        [
            "changed destination",
            "unrelated question",
            "inverted question",
            "second question",
            "unfinished answer",
            "questioning answer",
            "reconnect",
            "cancelled waiter",
            "stale question",
            "delayed old exchange",
            "yes before question",
            "new request",
            "send failure",
            "closed",
        ],
    )
    async def test_confirmation_cannot_authorize_another_transfer(self, monkeypatch, scenario):
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0)
        monkeypatch.setattr(openai_live, "_TRANSFER_CONFIRM_SECS", 0.3)
        dialled = []

        async def transferer(to):
            dialled.append(to)

        t = FakeLiveTransport([])
        if scenario == "send failure":

            async def fail(_event):
                raise OSError("disconnected")

            monkeypatch.setattr(t, "send", fail)
        s = LiveSession(t, reply_language="en", delegation_settle_ms=0)
        s.call_transferer = transferer
        async with asyncio.timeout(3):
            try:
                await s._dispatch(user("Operator", 100, 500))
                if scenario == "delayed old exchange":
                    s._generation_started_at = time.monotonic() - 6
                outcome = s.transfer_call("operator")
                await s._dispatch(user("No, no", 550, 850))
                s._user_fragment_at = time.monotonic() - 2
                if scenario != "send failure":
                    await t._commentary.wait()
                    assert s.transfer_call("operator") is outcome
                    question = t.commands("session.commentary.append")[0]["content"]
                    if scenario == "changed destination":
                        assert s.transfer_call("sales") is outcome
                        assert s.transfer_call("operator") is outcome
                    elif scenario == "unrelated question":
                        question = "Are you still there?"
                    elif scenario == "inverted question":
                        question = "Should I cancel the transfer?"
                    elif scenario == "reconnect":
                        s._generation += 1
                    elif scenario == "cancelled waiter":
                        outcome.cancel()
                    elif scenario == "new request":
                        await s._dispatch(delegation("new", 2200))
                    elif scenario == "closed":
                        await s.close()
                    if scenario == "stale question":
                        await s._dispatch(agent_tx(question, 0, 100))
                        await s._dispatch(user("Yes.", 110, 300))
                    elif scenario == "yes before question":
                        await s._dispatch(agent_tx("One moment.", 1000, 1800))
                        await s._dispatch(agent_tx(question, 2500, 4100))
                        await s._dispatch(user("Yes.", 1900, 2200))
                    else:
                        await s._dispatch(agent_tx(question, 2500, 4100))
                        if scenario == "second question":
                            await s._dispatch(agent_tx(" Are you there?", 4110, 4300))
                        answer = {"unfinished answer": "Yes…", "questioning answer": "Yes?"}.get(scenario, "Yes.")
                        await s._dispatch(user(answer, 4400, 5100))
                    s._user_fragment_at = time.monotonic() - 2
                await s._end_call_task
                if not outcome.cancelled():
                    assert outcome.result() == ("closed" if scenario == "closed" else "cancelled")
                assert not dialled
                assert s.closed == (scenario == "closed")
            finally:
                await s.close()
                await s._close_row("assistant")
                await s._close_row("user")

    @pytest.mark.parametrize(
        "language, prefix, yes, tail",
        [
            ("en", "I was wondering if", "Yes", ", but don't transfer me"),
            ("es", "No me lo", "Sí", ", pero no me pases"),
            ("ca", "No em", "Sí", ", però no em passis"),
        ],
    )
    async def test_confirmation_waits_for_the_whole_answer(self, monkeypatch, language, prefix, yes, tail):
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0)
        dialled = []

        async def transferer(to):
            dialled.append(to)

        t = FakeLiveTransport([])
        s = LiveSession(t, reply_language=language)
        s.call_transferer = transferer
        async with asyncio.timeout(3):
            try:
                await s._dispatch(user("Operator", 100, 500))
                outcome = s.transfer_call("operator")
                await s._dispatch(user(prefix, 550, 850))
                s._user_fragment_at = time.monotonic() - 2
                await t._commentary.wait()
                question = t.commands("session.commentary.append")[0]["content"]
                await s._dispatch(agent_tx(question[:-1], 2500, 4090))
                await s._dispatch(agent_tx("?", 4090, 4100))
                await s._dispatch(user(yes, 4400, 4700))
                assert not outcome.done() and not dialled
                await s._dispatch(user(tail, 4700, 5300))
                s._user_fragment_at = time.monotonic() - 2
                assert await outcome == "cancelled"
                assert not s.closed and not dialled
            finally:
                await s.close()
                await s._close_row("assistant")
                await s._close_row("user")

    @pytest.mark.parametrize(
        "prefix, question, spoken, answer",
        [
            ("No, no", "Do you still want me to transfer your call?", "Should I put you through?", "Yes, please"),
            ("No me", "¿Quieres que te pase la llamada?", "¿Aún quieres que te transfiera?", "Sí, por favor"),
            ("No em", "Vols que et passi la trucada?", "Encara vols que et passi la trucada?", "Sí, si us plau"),
        ],
    )
    @pytest.mark.parametrize("scenario", ["same row", "thinking", "drop", "late announcement", "overlap"])
    async def test_confirmation_in_a_live_session(self, monkeypatch, prefix, question, spoken, answer, scenario):
        # Use the actual delegation and transcript reader, including an empty
        # tool response and a confirmation split across several wire events.
        outcomes = []
        dialled = []

        async def transferer(to):
            dialled.append(to)

        def handler(_messages):
            outcomes.append(s.transfer_call("operator"))
            t.release()
            return ""

        separate = scenario in {"thinking", "drop"}
        start = 3650 if scenario == "overlap" else 4400
        late = [agent_tx(" right away.", 1600, 2100)] if scenario == "late announcement" else []
        t = FakeLiveTransport(
            [
                user("Operator", 100, 500),
                delegation("d", 500),
                "<hold>",
                user(prefix, 1050, 1450) if separate else user(prefix, 550, 850),
                "<wait:commentary>",
                *late,
                agent_tx(spoken[:-1], 2500, 4000),
                agent_tx("?", 4000, 4100),
                user(answer, start, 5100),
            ],
            end_after=False,
        )
        agent = Agent(name="backend", model=TestModel(handler=handler))
        s = LiveSession(
            t,
            agent,
            delegation_settle_ms=0,
            row_gap_ms=200,
            row_close_slack_ms=50,
            stale_policy="drop" if scenario == "drop" else "thinking",
        )
        s.call_transferer = transferer
        async with asyncio.timeout(5):
            async for event in s.run(_mic()):
                if isinstance(event, TranscriptPartial) and prefix in event.text:
                    monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0)
        assert [outcome.result() for outcome in outcomes] == ["transferred"]
        assert dialled == ["operator"]
        commands = t.commands("session.commentary.append")
        assert len(commands) == 1 and commands[0]["delegation_id"] == "d"
        assert question in commands[0]["content"] and openai_live._NO_ANSWER not in commands[0]["content"]
        assert not t.commands("session.thinking.append")
        assert s.delegations["d"]["spoken"] and not s.delegations["d"]["stale"]

    @pytest.mark.parametrize(
        "language, refusal, yes",
        [("en", "I didn't say", "yes"), ("es", "No he dicho", "sí"), ("ca", "No he dit", "sí")],
    )
    @pytest.mark.parametrize("scenario", ["mixed question", "split refusal", "before prompt", "fresh answer"])
    async def test_confirmation_requires_a_fresh_utterance(self, language, refusal, yes, scenario):
        s = LiveSession(FakeLiveTransport([]), reply_language=language)
        question = openai_live._TRANSFER_QUESTIONS[language]
        async with asyncio.timeout(2):
            try:
                # The first fragment of the refusal may have arrived before
                # we even asked. The last word alone sounds like consent.
                if scenario == "before prompt":
                    await s._dispatch(user(refusal, 1200, 1700))
                start = len(s.fragments)
                if scenario in {"mixed question", "fresh answer"}:
                    await s._dispatch(agent_tx("One moment. " + question, 2000, 4000))
                    await s._dispatch(user(yes, 2100, 2400))
                    if scenario == "fresh answer":
                        await s._dispatch(user(yes, 4300, 4600))
                else:
                    await s._dispatch(agent_tx(question, 2000, 4000))
                    if scenario == "split refusal":
                        await s._dispatch(user(refusal, 1800, 2300))
                    await s._dispatch(user(" " + yes, 2400, 2700))
                answer = s._transfer_answer(start, 1700)
                assert (answer is True) == (scenario == "fresh answer")
            finally:
                await s._close_row("assistant")
                await s._close_row("user")

    async def test_transfer_only_waits_for_new_speech_using_the_configured_row_timeout(self):
        s = LiveSession(FakeLiveTransport([]), row_gap_ms=800, row_close_slack_ms=1200)
        try:
            await s._dispatch(user("A person", 100, 500))
            request = {"created_frag_idx": 0, "prompt_frag_idx": 1}
            assert not s._transfer_speech_pending(request, s._user_fragment_at)
            await s._dispatch(user("No, no", 550, 850))
            assert s._transfer_speech_pending(request, s._user_fragment_at + 1.75)
            await s._dispatch(user(" robot", 850, 1300))
            assert s._transfer_speech_pending(request, s._user_fragment_at + 1.75)
            assert not s._transfer_speech_pending(request, s._user_fragment_at + 2.01)
        finally:
            await s._close_row("user")

    async def test_transfer_deadline_during_caller_speech_keeps_call(self, monkeypatch):
        monkeypatch.setattr(openai_live, "_GOODBYE_MAX_SECS", 0)

        async def transferer(_to):
            pytest.fail("The caller was still speaking at the deadline")

        s = LiveSession(FakeLiveTransport([]))
        s.call_transferer = transferer
        try:
            await s._dispatch(user("A person", 100, 500))
            outcome = s.transfer_call("operator")
            await s._dispatch(user("I", 550, 650))
            assert await asyncio.wait_for(outcome, 2) == "cancelled"
            assert not s.closed
        finally:
            await s.close()
            await s._close_row("user")

    @pytest.mark.parametrize("text", ["Cancel it", "Stop that", "Please cancel it", "No thanks"])
    async def test_transfer_distinguishes_delayed_request_from_withdrawal(self, text):
        # Same text and arrival order. Only the time of speech changes.
        for start, expected in [(100, False), (1300, True)]:
            s = LiveSession(FakeLiveTransport([]))
            request = {"created_frag_idx": 0, "generation": 0, "offset_ms": 1200}
            async with asyncio.timeout(2):
                try:
                    await s._dispatch(agent_tx("One moment", 1250, 1700))
                    await s._dispatch(user(text, start, start + 500))
                    assert (s._transfer_decision(request) == "cancel") is expected
                finally:
                    await s._close_row("assistant")
                    await s._close_row("user")

    async def test_objection_while_tool_is_pending_blocks_transfer(self, monkeypatch):
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0)
        objection = asyncio.Event()
        dialled = []

        async def transferer(to):
            dialled.append(to)

        async def backend(session, _did, _prompt):
            nonlocal outcome
            t.release()
            await asyncio.wait_for(objection.wait(), 2)
            outcome = session.transfer_call("operator")
            return "Putting you through."

        t = FakeLiveTransport(
            [user("A person", 100, 400), delegation("d", 400), "<hold>", user("Stop!", 3100, 3300)], end_after=False
        )
        s = LiveSession(t, on_delegation=backend, delegation_settle_ms=0)
        s.call_transferer = transferer
        outcome = None
        async with asyncio.timeout(5):
            async for event in s.run(_mic()):
                if isinstance(event, TranscriptPartial) and "Stop!" in event.text:
                    objection.set()
                if isinstance(event, DelegationResult):
                    assert await outcome == "cancelled"
                    await s.close()
        assert outcome.result() == "cancelled" and not dialled

    @pytest.mark.parametrize("carrier_responds", [True, False])
    async def test_media_close_waits_for_in_flight_transfer(self, monkeypatch, carrier_responds):
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0)
        if not carrier_responds:
            monkeypatch.setattr(VoiceSession, "TRANSFER_CLOSE_GRACE_SECS", 0)
        t = FakeLiveTransport([], end_after=False)
        s = LiveSession(t)
        carrier_reply = asyncio.Event()

        async def transferer(_to):
            await s.close()  # the carrier closes media before answering the API request
            await carrier_reply.wait()

        original_cleanup = s._cleanup

        async def cleanup():
            if carrier_responds:
                asyncio.get_running_loop().call_soon(carrier_reply.set)
            await original_cleanup()

        monkeypatch.setattr(s, "_cleanup", cleanup)
        s.call_transferer = transferer
        async with asyncio.timeout(5):
            async for event in s.run(_mic()):
                if isinstance(event, SessionStarted):
                    outcome = s.transfer_call("operator")
            assert await outcome == ("transferred" if carrier_responds else "closed")

    async def test_transfer_call_hands_the_call_on_then_closes(self, monkeypatch):
        monkeypatch.setattr(openai_live, "_GOODBYE_QUIET_SECS", 0.05)
        dialled: list[str] = []
        outcomes: list = []

        async def transferer(to: str) -> None:
            dialled.append(to)

        async def backend(session, _d, _p):
            outcomes.append(session.transfer_call(" +34931234567 "))
            return "Tell them you are putting them through."

        script = [
            user(" a person please", 1000, 1800),
            0.3,
            delegation("d1", 1800),
            "<wait:commentary>",
            audio(SPEECH),
            "<hold>",
        ]
        t = FakeLiveTransport(script, end_after=False)
        s = LiveSession(t, on_delegation=backend, delegation_settle_ms=0)
        assert s.can_transfer is False
        s.call_transferer = transferer
        assert s.can_transfer is True
        events = await _collect(s)
        assert dialled == ["+34931234567"] and await outcomes[0] == "transferred"
        assert isinstance(events[-1], SessionEnded)

    async def test_failed_transfer_keeps_the_call(self, monkeypatch):
        monkeypatch.setattr(openai_live, "_GOODBYE_QUIET_SECS", 0.05)
        monkeypatch.setattr(openai_live, "_GOODBYE_START_SECS", 0.1)
        outcomes: list = []

        async def transferer(_to: str) -> None:
            raise RuntimeError("carrier said no")

        async def backend(session, _d, _p):
            outcomes.append(session.transfer_call("+34931234567"))
            return "Putting you through."

        script = [user(" a person", 1000, 1800), 0.3, delegation("d1", 1800), "<wait:commentary>", 0.5, CLOSED]
        t = FakeLiveTransport(script)
        s = LiveSession(t, on_delegation=backend, delegation_settle_ms=0)
        s.call_transferer = transferer
        await _collect(s)
        assert await outcomes[0] == "failed"
        assert any("did not go through" in c["content"] for c in t.commands("session.thinking.append"))

    async def test_transfer_needs_a_transferer_and_a_number(self):
        s = LiveSession(FakeLiveTransport([CLOSED]), on_delegation=None)
        with pytest.raises(RuntimeError, match="cannot be transferred"):
            s.transfer_call("+34931234567")
        with pytest.raises(ValueError):
            s.transfer_call("  ")

    async def test_notify_is_refused_by_name(self):
        s = LiveSession(FakeLiveTransport([CLOSED]), on_delegation=None)
        assert s.client_events is False
        with pytest.raises(NotImplementedError):
            await s.notify("Background task finished")


class _DeadSocket:
    def __init__(self):
        self.sent: list[str] = []
        self.closed = False

    async def send(self, raw: str) -> None:
        self.sent.append(raw)

    async def close(self) -> None:
        self.closed = True


class TestClientStartup:
    def test_speech_eagerness_goes_in_the_session(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        assert "speech_eagerness" not in OpenAILiveClient().session_config()
        assert OpenAILiveClient(speech_eagerness="low").session_config()["speech_eagerness"] == "low"
        with pytest.raises(ValueError, match="speech_eagerness"):
            OpenAILiveClient(speech_eagerness="eager")

    def test_startup_input_goes_ahead_of_history(self):
        c = OpenAILiveClient(input=[{"type": "message", "role": "user"}])
        assert c.add_startup_input([{"type": "message", "role": "developer"}]) is True
        assert [i["role"] for i in c.session_config()["input"]] == ["developer", "user"]
        c._ws = _DeadSocket()
        assert c.add_startup_input([{"type": "message", "role": "developer"}]) is False

    async def test_close_of_a_session_that_never_started_does_not_wait(self):
        c = OpenAILiveClient(api_key="sk-test")
        ws = c._ws = _DeadSocket()
        c._closed_event = asyncio.get_running_loop().create_future()
        usage = await asyncio.wait_for(c.close(timeout=30), 1)
        # No ``session.close`` to a session that does not exist, and no 30 s for its answer.
        assert usage is None and ws.sent == [] and ws.closed is True

    async def test_failed_start_write_aborts_the_prepared_socket(self, monkeypatch):
        client = pytest.importorskip("websockets.asyncio.client")

        class Broken(_DeadSocket):
            async def send(self, _raw):
                raise ConnectionError("socket lost")

        ws = Broken()

        async def connect(*_args, **_kwargs):
            return ws

        monkeypatch.setattr(client, "connect", connect)
        s = LiveSession(OpenAILiveClient(api_key="sk-test"))
        with pytest.raises(ConnectionError, match="socket lost"):
            await s.prepare()
        assert ws.closed

    async def test_rejected_reconnect_does_not_end_the_next_stream(self, monkeypatch):
        import json

        client = pytest.importorskip("websockets.asyncio.client")
        starts = iter([{"type": "error", "error": {"message": "retry later"}}, STARTED])

        class Socket(_DeadSocket):
            async def __aiter__(self):
                yield json.dumps(next(starts))
                yield json.dumps(CLOSED)

        async def connect(*_args, **_kwargs):
            return Socket()

        monkeypatch.setattr(client, "connect", connect)
        transport = OpenAILiveClient(api_key="sk-test")
        with pytest.raises(ConnectionError, match="retry later"):
            await transport.reconnect()
        await transport.reconnect()
        assert [e async for e in transport.events()] == [STARTED, CLOSED]
        await transport.close()
