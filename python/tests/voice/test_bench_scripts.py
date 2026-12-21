"""Offline checks of the scoring in the live voice scripts under ``benchmarks/voice``.

The scripts call real providers; only the pure parts that decide a pass, a recall or a
metric row are exercised here, on synthetic inputs.
"""

from __future__ import annotations

import asyncio
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from timbal.core.speculative_gate import SpeculativeGate, install_speculative_gate, reset_speculative_gate
from timbal.types.content import TextContent, ToolUseContent
from timbal.types.message import Message
from timbal.voice import AudioOutput, SessionStarted
from timbal.voice.session import _current_voice_session

BENCH = Path(__file__).resolve().parents[3] / "benchmarks" / "voice"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def dictation() -> ModuleType:
    return _load("dictation_eot")


@pytest.fixture(scope="module")
def support() -> ModuleType:
    return _load("simulate_support")


@pytest.fixture(scope="module")
def validate() -> ModuleType:
    return _load("validate_263")


@pytest.fixture(scope="module")
def backchannel() -> ModuleType:
    return _load("backchannel_call")


class TestVoiceCpuBench:
    @pytest.mark.parametrize("stagger_ms", [0, 10])
    async def test_starts_use_one_clock(self, monkeypatch, stagger_ms):
        bench = _load("bench_cpu")
        starts = []
        now = 0.0

        def start():
            nonlocal now
            starts.append(now)
            now += 0.002  # work between launches

        async def sleep(delay):
            nonlocal now
            assert stagger_ms
            now += delay

        monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: now))
        monkeypatch.setattr(bench, "asyncio", SimpleNamespace(sleep=sleep))
        await bench._start_sessions([SimpleNamespace(start=start) for _ in range(3)], stagger_ms)
        assert starts == pytest.approx([0, 0.010, 0.020] if stagger_ms else [0, 0.002, 0.004])

    @pytest.mark.parametrize("available", [None, False, True])
    async def test_streaming_benchmark_needs_live_audio_scoring(self, available):
        from unittest.mock import AsyncMock

        bench = _load("bench_cpu")
        detector = bench.StreamingAudioTurnDetector()
        if available is not None:
            detector._stream = SimpleNamespace(available=available)
        session = SimpleNamespace(turn_detector=detector, close=AsyncMock())
        window = bench.Window()
        await bench.SessionRunner(session, b"", window).stop()
        assert window.errors == ([] if available else ["Turn Mini unavailable during local_streaming benchmark"])
        session.close.assert_awaited_once()

    def test_a_silent_run_cannot_define_capacity(self):
        bench = _load("bench_cpu")
        rung = bench.Rung(
            sessions=1,
            wall_secs=10,
            cpu_secs=0.1,
            loop_lag_p50=1,
            loop_lag_p99=2,
            loop_lag_max=3,
            late_frames_pct=0,
            frame_late_p99=0,
            turns=0,
            first_audio_p95=None,
        )
        assert not rung.healthy(20, 1)
        rung.turns, rung.first_audio_p95 = 1, 25
        assert rung.healthy(20, 1)
        assert not rung.healthy(20, 1, latency_budget_ms=20)

    @pytest.mark.parametrize(("at_audio", "at_end"), [(True, True), (False, True), (True, False)])
    async def test_first_chunk_and_sdk_timer_share_the_turn_window(self, monkeypatch, at_audio, at_end):
        from timbal.voice.metrics import TurnMetrics

        bench = _load("bench_cpu")
        window = bench.Window(active=at_audio)
        session = SimpleNamespace(
            playback=SimpleNamespace(on_audio_emitted=lambda _size: None),
            stt=SimpleNamespace(committed_at=1.0),
        )
        monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: 1.25))

        async def run(_mic):
            yield AudioOutput(data=b"00")  # previous reply
            yield bench.TranscriptCommitted(text="question")
            yield AudioOutput(data=b"01")
            yield AudioOutput(data=b"02")
            window.active = at_end
            yield bench.TurnMetricsEvent(
                metrics=TurnMetrics(
                    turn_index=1,
                    user_text_chars=8,
                    eou_to_first_audio_ms=30,
                    turn_total_ms=300,
                    interrupted=True,
                    tts_segments=1,
                    audio_bytes=4,
                )
            )

        session.run = run
        await bench.SessionRunner(session, b"", window)._consume()
        assert not window.errors
        assert window.stt_to_audio == ([250] if at_end else [])
        assert window.turn_latencies == ([30] if at_end else [])
        assert window.interrupted == int(at_end)


class _EarlyEndSession:
    """A session whose stream ends soon after it starts: no error, no ``SessionEnded`` (an STT socket that closed
    cleanly). Nothing it is fed is read, so the caller's script is still speaking when the stream ends.
    """

    def __init__(self) -> None:
        self.closed = False
        self.playback = SimpleNamespace(on_playback_ack=lambda _ms: None)
        self.stt = object()
        self.tts = object()
        self.audio_input = SimpleNamespace(extra={}, language="en")
        self.reply_language = None

    def effective_reply_language(self) -> None:
        return None

    async def run(self, _stream):
        yield SessionStarted()
        await asyncio.sleep(0.2)

    async def close(self) -> None:
        self.closed = True


def _metric(ms: float) -> dict[str, float]:
    return {"speech_end_to_transcript_ms": ms, "eou_to_llm_first_token_ms": ms, "eou_to_first_audio_ms": ms}


class TestDictation:
    def test_recall_counts_whole_words_as_often_as_expected(self, dictation: ModuleType) -> None:
        # Letters inside "the" / "name" / "is" are not the spelled E and S.
        assert dictation.recall("name", "The name is J, O, N") == 0.6
        assert dictation.recall("name", "The name is J, O, N, um, E, S.") == 1.0
        assert dictation.recall("digits", "My number is four one five") == 0.3
        # 415 555 0199 has four fives; three of them is not all of them.
        assert dictation.recall("digits", "My number is four one five, um, five five, oh one nine nine.") == 0.9
        assert dictation.recall("digits", dictation.CLIPS["digits"]) == 1.0

    def test_a_split_clip_keeps_its_fragments_and_the_next_clip_its_own_turn(self, dictation: ModuleType) -> None:
        run = {
            "patience": False,
            "speculative": False,
            "commits": [
                {"text": "What time is it?", "replace": False},
                {"text": "My number is four one five,", "replace": False},
                {"text": "five five five, oh one nine nine.", "replace": False},
                {"text": "The name is J, O, N, um, E, S.", "replace": False},
            ],
            "metrics": [_metric(100), _metric(200), _metric(300), _metric(400)],
            "clip_starts": [
                {"label": "control", "commit": 0, "metric": 0},
                {"label": "digits", "commit": 1, "metric": 1},
                {"label": "name", "commit": 3, "metric": 3},
            ],
        }
        rows = dictation._rows([run], patience=False)
        digits = rows["digits"]["recall"][0]
        name = rows["name"]["recall"][0]
        assert digits["speech_end_to_transcript_ms"] == 200
        assert digits["transcript"] == "My number is four one five,"
        assert digits["turns"] == 2
        assert digits["fragments"] == ["My number is four one five,", "five five five, oh one nine nine."]
        assert name["speech_end_to_transcript_ms"] == 400
        assert name["recall"] == 1.0

    def test_a_cut_merged_back_by_a_replace_still_scores_as_cut(self, dictation: ModuleType) -> None:
        # The first turn ended at "four one five," (interrupted); the session then merged the rest into
        # that line. Its timings are the cut turn's, so its text must be the cut text too.
        run = {
            "patience": False,
            "speculative": False,
            "commits": [
                {"text": "What time is it?", "replace": False},
                {"text": "My number is four one five,", "replace": False},
                {"text": dictation.CLIPS["digits"], "replace": True},
            ],
            "metrics": [_metric(100), {**_metric(150), "interrupted": True}, _metric(900)],
            "clip_starts": [
                {"label": "control", "commit": 0, "metric": 0},
                {"label": "digits", "commit": 1, "metric": 1},
            ],
        }
        digits = dictation._rows([run], patience=False)["digits"]["recall"][0]
        assert digits["speech_end_to_transcript_ms"] == 150
        assert digits["transcript"] == "My number is four one five,"
        assert digits["recall"] == 0.3
        assert digits["fragments"] == [dictation.CLIPS["digits"]]

    def test_a_clip_no_turn_answered_is_still_a_row(self, dictation: ModuleType) -> None:
        run = {
            "patience": False,
            "speculative": False,
            "commits": [{"text": "What time is it?"}, {"text": "The name is J, O, N, um, E, S."}],
            "metrics": [_metric(100), _metric(400)],
            "clip_starts": [
                {"label": "control", "commit": 0, "metric": 0},
                {"label": "digits", "commit": 1, "metric": 1},
                {"label": "name", "commit": 1, "metric": 1},
            ],
        }
        digits = dictation._rows([run], patience=False)["digits"]["recall"]
        assert digits == [
            {
                "speech_end_to_transcript_ms": None,
                "eou_to_llm_first_token_ms": None,
                "eou_to_first_audio_ms": None,
                "recall": 0.0,
                "transcript": "",
                "fragments": [],
                "turns": 0,
            }
        ]

    def test_a_spelling_scores_however_the_recognizer_wrote_it(self, dictation: ModuleType) -> None:
        for whole in ("The name is JON, um, ES.", "The name is Jones.", "The name is J.O.N.E.S."):
            assert dictation.recall("name", whole) == 1.0, whole
        for cut in ("The name is JON", "The name is Jon", "The name is J, O, N"):
            assert dictation.recall("name", cut) == 0.6, cut

    def test_a_timed_out_call_fails_the_run(self, dictation: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        stage = {"n": 0, "min": None, "median": None, "max": None, "p90": None, "p99": None, "note": "no samples"}
        finished = {"timeouts": [], "errors": [], "script_finished": True}

        async def run_dictation() -> dict:
            return {
                "speculation": {"exercised": True, "started": 1, "discarded": 1, **finished},
                "noise_snr8_n1": {"recall": 1.0, **finished},
                "baseline": {"digits": {"speech_end_to_transcript_ms": stage}},
                "entity_patience": {"digits": {"speech_end_to_transcript_ms": stage}},
                "runs": [{"name": "baseline_0", **finished, "timeouts": ["digits settle"]}],
            }

        monkeypatch.setenv(dictation.FLAG, "1")
        monkeypatch.setattr(dictation.gate, "missing_provider_keys", lambda: [])
        monkeypatch.setattr(dictation, "run_dictation", run_dictation)
        assert dictation.main() == 1

    async def test_a_call_whose_stream_ends_before_its_script_fails_the_run(
        self, dictation: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dictation, "_build", lambda *_, **__: _EarlyEndSession())
        clip = b"\x00" * 32000
        run = await dictation._one_session(
            "baseline_0", [("control", clip), ("digits", clip)], patience=False, speculative=False, out_dir=tmp_path
        )
        assert (run["timeouts"], run["errors"], run["script_finished"]) == ([], [], False)
        finished = {"timeouts": [], "errors": [], "script_finished": True}
        report = {
            "runs": [run, {**run, "name": "baseline_1", **finished}],
            "speculation": finished,
            "noise_snr8_n1": finished,
        }
        assert dictation.failed_calls(report) == ["baseline_0"]

    def test_a_replace_commit_rewrites_the_line_and_empty_text_drops_it(self, dictation: ModuleType) -> None:
        commits = [
            {"text": "four one", "replace": False},
            {"text": "four one five", "replace": True},
            {"text": "nine", "replace": False},
            {"text": "", "replace": True},
        ]
        assert dictation.bubbles(commits) == ["four one five"]


class TestSupportScenarios:
    def test_patterns_match_whole_words(self, support: ModuleType) -> None:
        assert not support.ORDER_1001.search("Lo reviso esta semana, mañana te digo.")
        assert support.ORDER_1001.search("Tu envío NM1001 va de camino.")
        assert support.ORDER_1001.search("Está preparado para Ana.")
        assert not support.ORDER_1001.search("El pedido 10010 no existe.")
        assert not support.STALE_1002.search("Unos mil doscientos metros.")
        assert support.STALE_1002.search("El pedido mil dos tiene la etiqueta impresa.")
        assert not support.FAREWELL.search("¿Quieres que tenga en cuenta algo?")
        assert not support.FAREWELL.search("A new byelaw for the abbey.")
        assert support.FAREWELL.search("Gracias, que tengas un buen día.")

    def test_farewell_catches_every_goodbye_the_old_pattern_caught(self, support: ModuleType) -> None:
        old = re.compile(r"adi[oó]s|hasta luego|hasta pronto|que tenga|nos vemos|good\s*bye|bye", re.IGNORECASE)
        goodbyes = [
            "¡Adiós!",
            "Adios, que vaya bien.",
            "¡Hasta luego!",
            "Hasta pronto.",
            "Nos vemos.",
            "Goodbye!",
            "Good-bye.",
            "Bye-bye!",
            "Que tenga un buen día.",
            "Que tenga buen día.",
            "Que tenga muy buen día.",
            "¡Que tengas un gran día!",
            "Que tenga un lindo día.",
            "Gracias por llamar, que tenga un estupendo día.",
            "Que tenga un día estupendo.",
            "Que tengas un día genial.",
            "Que tenga un buen fin de semana.",
            "Que tengan un buen día.",
            "Que tenga una excelente tarde.",
            "Que tengas buenas noches.",
            "¡Que tengas suerte!",
            "Que tenga un buen viaje.",
        ]
        for text in goodbyes:
            assert old.search(text), text
            assert support.FAREWELL.search(text), text

    def test_farewell_is_a_wish_of_its_own_on_any_part_of_the_day(self, support: ModuleType) -> None:
        goodbyes = [
            "Que tenga un buen resto del día.",
            "¡Que tengas un excelente resto de la tarde!",
            "Muchas gracias y que tengas un buen día.",
            "Bueno, pues que tengáis un buen fin de semana.",
            "Espero que tengas un buen viaje.",
            "Te deseo que tengas suerte.",
            "Adiós.\nQue tengas buenas noches.",
            "Bueno… que tengas un buen día.",
            "«Que tenga un buen día»",
            "“Que tengas buenas noches”",
        ]
        for text in goodbyes:
            assert support.FAREWELL.search(text), text
        not_goodbyes = [
            "Lo cambio para que tengas el envío esta semana.",
            "Le aviso para que tenga noticias en unos días.",
            "Lo dejo anotado hasta que tenga noticias en unos días.",
            "Le llega esta semana.",
            # A time the wish is placed in, not a part of the day it wishes well.
            "Espero que tenga noticias en unos días.",
            "Espero que tenga tiempo esta tarde.",
        ]
        for text in not_goodbyes:
            assert not support.FAREWELL.search(text), text

    def test_a_goodbye_is_one_per_model_call_that_says_it(self, support: ModuleType) -> None:
        def run(t0_ms: float, *texts: str) -> SimpleNamespace:
            """A run's trace: one model call per text, a second apart. An empty text only called a tool."""
            spans = []
            for i, text in enumerate(texts):
                content = [TextContent(text=text)] if text else [ToolUseContent(id=f"c{i}", name="end_call", input={})]
                output = Message(role="assistant", content=content)
                spans.append(
                    SimpleNamespace(
                        path="a.llm", t0=t0_ms + i * 1000, t1=t0_ms + i * 1000 + 500, metadata={}, output=output
                    )
                )
            return SimpleNamespace(as_records=lambda: spans)

        def call(storage: dict, replies: list[tuple[str, str]]) -> object:
            c = support.Call(name="t", t0=0.0, wall0=0.0, speaker=support.Speaker(), line=None, storage=storage)
            c.timeline = [
                {"t": 1.0 + 2 * i, "kind": "agent_done", "text": text, "run_id": run_id}
                for i, (run_id, text) in enumerate(replies)
            ]
            return c

        # One model call: one goodbye, however many sentences it says it in.
        for text in ("¡Adiós! Que tengas un buen día.", "¡Hasta luego! Que tenga un buen día.", "Adiós. Hasta pronto."):
            assert call({"r": run(500, text)}, [("r", text)]).farewells_after(0.0) == [text]
        storage = {
            "order": run(500, "El pedido está en tránsito."),
            # A goodbye, an end_call the caller's "wait" refused, a second goodbye: one reply, two model calls.
            "refused": run(2500, "¡Adiós!", "¡Hasta luego!"),
            # The model hung up without a word: the session said goodbye for it.
            "silent": run(4500, ""),
            # A speculative run that was discarded: its goodbye was never spoken.
            "discarded": run(6500, "¡Adiós!"),
        }
        c = call(
            storage,
            [
                ("order", "El pedido está en tránsito."),
                ("refused", "¡Adiós! ¡Hasta luego!"),
                ("silent", "Adiós."),
            ],
        )
        assert c.farewells_after(0.0) == ["¡Adiós!", "¡Hasta luego!", "Adiós."]
        assert c.farewells_after(4.0) == ["Adiós."]
        assert support.FAREWELL.sub("", "Adiós, que tengas un buen día.").strip(" .,!¡") == ""

    def test_an_open_end_call_span_bounds_the_hangup_by_its_start(self, support: ModuleType) -> None:
        runs = [
            {
                "spans": [
                    {"path": "a.llm", "kind": "llm", "t0": 0.5, "t1": 0.9, "output": None},
                    {"path": "a.end_call", "kind": "tool", "t0": 1.0, "t1": None, "output": "Ending the call."},
                    {"path": "a.llm", "kind": "llm", "t0": 2.0, "t1": None, "output": None},
                ]
            }
        ]
        assert support.llm_calls_after_committed_hangup(runs) == 1

    def test_a_script_that_raised_or_never_ran_is_a_failure(self, support: ModuleType) -> None:
        cancelled = asyncio.CancelledError()
        crashed = support.task_failures(
            {"playback acks": cancelled, "scenario script": RuntimeError("boom")}, started=True, finished=False
        )
        assert crashed == ["scenario script raised RuntimeError: boom"]
        assert support.task_failures({}, started=False, finished=False)
        assert support.task_failures(
            {"playback acks": cancelled, "scenario script": cancelled}, started=True, finished=False
        ) == ["scenario script did not finish"]
        assert (
            support.task_failures({"playback acks": cancelled, "scenario script": None}, started=True, finished=True)
            == []
        )


class TestValidate263:
    async def test_only_a_handler_started_before_confirmation_escapes(self, validate: ModuleType) -> None:
        calls, note_account = validate._effects()
        gate = SpeculativeGate()
        token = install_speculative_gate(gate)
        try:
            assert await note_account("one") == "held"
            gate.confirm()
            assert await note_account("two") == "noted two"
        finally:
            reset_speculative_gate(token)
        assert await note_account("three") == "noted three"
        assert [call["before_confirmation"] for call in calls] == [True, False, False]

    async def test_an_unsettled_attempt_without_a_gate_escapes(self, validate: ModuleType) -> None:
        # A speculative turn whose tools run with no gate installed: the regression the probe exists for.
        calls, note_account = validate._effects()
        session = SimpleNamespace(_speculative_attempt=SimpleNamespace(settled=False))
        token = _current_voice_session.set(session)
        try:
            assert await note_account("one") == "held"
            session._speculative_attempt.settled = True
            assert await note_account("two") == "noted two"
        finally:
            _current_voice_session.reset(token)
        assert [call["before_confirmation"] for call in calls] == [True, False]

    def test_recall_digits_needs_whole_words_and_every_five(self, validate: ModuleType) -> None:
        assert validate.recall_digits("four one five five five five oh one nine nine") == 1.0
        assert validate.recall_digits("four one five five five oh one nine nine") == 0.9
        assert validate.recall_digits("four phone five five five five oh nine nine") == 0.8

    def test_an_unwritable_artifact_dir_keeps_the_report(
        self, validate: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("x")
        monkeypatch.setattr(validate, "ARTIFACT_DIR", blocker / "artifacts")
        out = tmp_path / "out"
        out.mkdir()
        (out / "index.json").write_text("{}")
        report: dict = {}
        validate._publish(report, out, "index.json")
        assert "artifact_dir" not in report
        assert report["artifact_error"]
        monkeypatch.setattr(validate, "ARTIFACT_DIR", tmp_path / "artifacts")
        validate._publish(report, out, "index.json")
        assert (tmp_path / "artifacts" / "out" / "index.json").exists()
        assert report["artifact_dir"] == str(tmp_path / "artifacts" / "out")

    @pytest.fixture
    def followup(self, validate: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
        """``run_followup`` with its providers replaced: clips are silence, each call returns ``rows[name]``."""
        rows: dict[str, dict] = {}

        async def synthesize_clips(texts):
            return {text: b"\x00" * 320 for text in texts}

        async def drive(name, *_):
            row = {"assistant_spoken": "", "commits": [], "interrupts": [], "metrics": [], "timeouts": [], "errors": []}
            return {"name": name, **row, "script_finished": True, **rows.get(name, {})}

        monkeypatch.setattr(validate, "synthesize_clips", synthesize_clips)
        monkeypatch.setattr(validate, "_session", lambda name, *_, **__: SimpleNamespace(name=name))
        monkeypatch.setattr(validate, "_drive", drive)
        monkeypatch.setattr(validate, "ARTIFACT_DIR", tmp_path / "artifacts")
        monkeypatch.setattr(validate.gate, "RESULTS_DIR", tmp_path / "results" / "acceptance")
        return rows

    async def test_a_line_a_replace_merged_is_read_once(self, validate: ModuleType, followup: dict, tmp_path) -> None:
        followup["hesitation_patience"] = {
            "commits": [
                {"text": "My number is four one five.", "replace": False},
                {"text": "My number is four one five. Five five oh one nine nine.", "replace": True},
            ]
        }
        report = await validate.run_followup(tmp_path / "out")
        assert report["patience_recall"] == 0.9

    def test_a_timed_out_follow_up_call_fails_the_run(
        self, validate: ModuleType, followup: dict, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        followup["hesitation_patience"] = {"timeouts": ["metrics"]}
        monkeypatch.setenv("TIMBAL_VOICE_VALIDATE_263_FOLLOWUP", "1")
        assert validate.main() == 1

    def test_a_timed_out_call_fails_the_run(self, validate: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        async def run_validation(_out_dir):
            call = {"timeouts": [], "errors": [], "script_finished": True}
            return {
                "artifact_dir": None,
                "language": [
                    {"name": "en", "judged_language": "en", "language_ok": True, "assistant_spoken": "Hi.", **call}
                ],
                "turn_resumed": {
                    "reproduced": True,
                    "effects_escaped": False,
                    "runs": [
                        {
                            "name": "resume_0_6",
                            "speculative_started": 1,
                            "speculative_discarded": 1,
                            "tool_effects": ["two"],
                            **call,
                        }
                    ],
                },
                "recovery": [
                    {
                        "name": "genuine_weather",
                        "heard_prefix": "",
                        "canary_spoken": False,
                        "weather_addressed": True,
                        "interrupts": [],
                        **call,
                    }
                ],
                "dictation": [{"name": "long_hesitation", "transcript": "", **call, "timeouts": ["metrics"]}],
            }

        monkeypatch.delenv("TIMBAL_VOICE_VALIDATE_263_FOLLOWUP", raising=False)
        monkeypatch.setenv(validate.FLAG, "1")
        monkeypatch.setattr(validate.gate, "missing_provider_keys", lambda: [])
        monkeypatch.setattr(validate, "run_validation", run_validation)
        assert validate.main() == 1

    async def test_a_call_whose_stream_ends_before_its_script_fails_the_run(
        self, validate: ModuleType, tmp_path: Path
    ) -> None:
        async def steps(state, feeder, _playback):
            await validate.gate._say(feeder, b"\x00" * 32000)
            await validate.gate._wait(lambda: bool(state.dones), 25, "reply", state)

        row = await validate._drive("unset_pin_en", _EarlyEndSession(), steps, tmp_path)
        assert (row["timeouts"], row["errors"], row["script_finished"]) == ([], [], False)
        finished = {**row, "name": "follow_spanish", "script_finished": True}
        assert validate.failed_calls([row, finished]) == ["unset_pin_en"]

    async def test_a_reply_still_speaking_is_not_a_stall(
        self, validate: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Every clock read is 5 s on, so the wait polls a fake call 5 s at a time and no real time decides anything.
        clock = SimpleNamespace(t=0.0)

        def monotonic() -> float:
            clock.t += 5.0
            return clock.t

        monkeypatch.setattr(validate, "time", SimpleNamespace(monotonic=monotonic))
        state = validate.gate.CallState(name="backchannel_yeah", t0=0.0)

        def story_over() -> bool:
            # A slow voice: a chunk every 10 s for 60 s, then the reply's end.
            if clock.t >= 60:
                return True
            if clock.t % 10 == 0:
                state.audio.extend(b"\x00" * 320)
            return False

        assert await validate._wait_while_speaking(state, story_over, 20, "after interrupt")
        assert state.timeouts == []
        # No audio and no end for 20 s: a stall.
        assert not await validate._wait_while_speaking(state, lambda: False, 20, "after interrupt")
        assert state.timeouts == ["after interrupt"]


class TestBackchannelCall:
    async def test_a_call_no_turn_answers_is_a_timeout(
        self, backchannel: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import time as real_time

        base = real_time.monotonic()
        # 200x wall clock for the script under test only: its 25 s wait for an answer takes 0.125 s.
        monkeypatch.setattr(
            backchannel, "time", SimpleNamespace(monotonic=lambda: base + (real_time.monotonic() - base) * 200)
        )

        class Session:
            closed = False
            playback = SimpleNamespace(on_playback_ack=lambda _ms: None)

            async def run(self, stream):
                yield SessionStarted()
                yield AudioOutput(data=b"\x00" * 640)
                async for _ in stream:  # the agent never answers
                    pass

            async def close(self):
                self.closed = True

        monkeypatch.setattr(backchannel, "build_session", lambda *_, **__: Session())
        row = await asyncio.wait_for(
            backchannel.one_call("question", b"\x00" * 3200, [], SimpleNamespace(wav=None), backchannel=False), 30
        )
        assert row["reply_ms"] is None
        assert row["timeouts"] == ["answering turn 25s"]
