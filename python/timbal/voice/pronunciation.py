"""A spoken form for words the voice reads badly, in the text sent to the voice and nowhere else.

A neural voice decides take by take how to read an acronym. Measured on
ElevenLabs ``eleven_v3_conversational`` (``benchmarks/voice/tts_acronyms.py``,
18 takes of each, the time from the word before the term to the word after
it): "DNI" took a median of 0.95 s and anything from 0.54 to 1.90 s, "NIE"
1.32 s (0.56 to 2.24) and "CIF" 1.20 s (0.90 to 1.84). Written the way it is
said, "deneí" took 0.48 s (0.34 to 0.88), "níe" 0.43 s (0.26 to 0.72) and
"cif" 0.46 s (0.38 to 0.74). Other voices need other terms, or none:
``eleven_multilingual_v2`` read the same acronyms in 0.45 to 0.60 s as written.

``VoiceConfig.pronunciations`` maps a term to that spoken form. Reply deltas,
the transcript and the model's memory keep the model's own spelling.

Pure text. :class:`Pronouncer` holds the compiled terms of one call.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from .config import language_key

ANY_LANGUAGE = "*"


class Pronouncer:
    """Replaces whole terms, in the letter case they were given.

    ``pronunciations`` is ``{term: spoken}`` for every language, or
    ``{language: {term: spoken}}`` with ``"*"`` for all of them (a language's
    own entry for a term wins). A term matches when no letter, digit or
    underscore touches it, so ``"NIE"`` is replaced in ``"el NIE."`` and left
    alone in ``"NIEs"`` and ``"DNIE"``. The longest term wins where two overlap.
    """

    def __init__(self, pronunciations: Mapping[str, str] | Mapping[str, Mapping[str, str]] | None) -> None:
        self._by_language: dict[str, dict[str, str]] = {}
        for key, value in (pronunciations or {}).items():
            if isinstance(value, Mapping):
                self._by_language.setdefault(language_key(key) or ANY_LANGUAGE, {}).update(value)
            else:
                self._by_language.setdefault(ANY_LANGUAGE, {})[key] = value
        self._compiled: dict[str, tuple[re.Pattern[str], dict[str, str]] | None] = {}

    def __bool__(self) -> bool:
        return any(self._by_language.values())

    def terms(self, language: str | None) -> dict[str, str]:
        """The terms that apply to ``language``: the ones for every language, then its own."""
        terms = dict(self._by_language.get(ANY_LANGUAGE, {}))
        key = language_key(language)
        if key and key != ANY_LANGUAGE:
            terms.update(self._by_language.get(key, {}))
        return terms

    def apply(self, text: str, language: str | None) -> str:
        """``text`` with each term replaced by its spoken form."""
        key = language_key(language)
        if key not in self._compiled:
            terms = self.terms(language)
            pattern = None
            if terms:
                longest_first = sorted(terms, key=len, reverse=True)
                pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(term) for term in longest_first) + r")(?!\w)")
            self._compiled[key] = (pattern, terms) if pattern is not None else None
        compiled = self._compiled[key]
        if compiled is None or not text:
            return text
        pattern, terms = compiled
        return pattern.sub(lambda match: terms[match.group()], text)


_DIGITS = {
    "en": "zero one two three four five six seven eight nine".split(),
    "es": "cero uno dos tres cuatro cinco seis siete ocho nueve".split(),
    "ca": "zero u dos tres quatre cinc sis set vuit nou".split(),
}
_DIGIT_HINTS = {
    "en": re.compile(r"\b(?:repeat|digits?|number|phone|read back|it is|it's)\b"),
    "es": re.compile(r"\b(?:repite|dígitos?|teléfono|qué número|es)\b"),
    "ca": re.compile(r"\b(?:repeteix|dígits?|telèfon|quin número|és)\b"),
}


def digit_language_hint(text: str) -> str | None:
    """Only unambiguous readback cues can override a transcriber's language hint."""
    words = text.casefold().replace("’", "'")
    matches = [lang for lang, pattern in _DIGIT_HINTS.items() if pattern.search(words)]
    return matches[0] if len(matches) == 1 else None


# Consume the whole run before checking its length. Never voice the last
# nine digits of a longer, grouped number as a separate reference.
_DIGIT_SEQUENCE = re.compile(r"[0-9]+(?:[ \u00a0-][0-9]+)*")
_BEFORE = re.compile(r"(?:[\w./@#=+-]|[0-9],|[$€£¥]\s*)$")
_AFTER = re.compile(r"(?:[\w/@=-]|[.,][\w]|[\s]*(?:[%€$£¥]|(?:euros?|dollars?|USD|EUR|GBP)\b))", re.I)


def read_digits(text: str, lengths: list[int], language: str | None) -> str:
    """Speak selected plain digit strings, preserving zeros and grouping by threes."""
    words = _DIGITS.get(language_key(language))
    if not words:
        return text

    def expand(match: re.Match[str]) -> str:
        token = match.group()
        groups = re.split(r"[ \u00a0-]", token)
        if len(groups) > 1 and any(len(group) != 3 for group in groups):
            return token
        digits = "".join(groups)
        if len(digits) not in lengths or _BEFORE.search(text[: match.start()]) or _AFTER.match(text, match.end()):
            return token
        return ", ".join(" ".join(words[int(d)] for d in digits[i : i + 3]) for i in range(0, len(digits), 3))

    return _DIGIT_SEQUENCE.sub(expand, text)
