"""Offline checks of the scoring in the live voice scripts under ``benchmarks/voice``.

The scripts call real providers; only the pure parts that decide a pass, a recall or a
metric row are exercised here, on synthetic inputs.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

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

    def test_a_replace_commit_rewrites_the_line_and_empty_text_drops_it(self, dictation: ModuleType) -> None:
        commits = [
            {"text": "four one", "replace": False},
            {"text": "four one five", "replace": True},
            {"text": "nine", "replace": False},
            {"text": "", "replace": True},
        ]
        assert dictation.bubbles(commits) == ["four one five"]
