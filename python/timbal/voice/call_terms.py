"""The caller's own words, for the transcriber to listen for.

A streaming transcriber hears each phrase on its own. It has no idea what the
caller said a minute ago, so a word it got right then can come back as a more
common one when it returns inside a name or an email. In the call this was
written for, the caller said they sold "bicis" and gave their address as
"pedro arroba bicis pedro punto com" a minute later. The transcriber wrote
"Business Pedro".

The only thing a transcriber takes from outside the audio is its list of
keyterms. :class:`CallTerms` keeps the words the caller has used so far, and
:meth:`CallTerms.merged` puts them after the agent's own ``keyterms``. The
session sends that list after every caller turn that gets a reply
(``VoiceConfig.keyterms_from_call``).

What it does not do:

- It does not correct a word the transcriber got wrong the first time. That
  word is learned as it was written, so the list can hold the mistake next to
  the right word.
- It does not know which words matter. It takes every word of four letters or
  more that is not one of the commonest Spanish or English ones, and when the
  list is full it drops the words the caller used longest ago.
"""

from __future__ import annotations

import re
import unicodedata

from .config import KEYTERMS_MAX

# Whole runs of letters, in any script. A longer run is not a word: a language
# written without spaces gives whole sentences here.
_WORD = re.compile(r"(?<![^\W\d_])[^\W\d_]{4,24}(?![^\W\d_])")

# Words of four letters or more that say nothing about the call. Folded: lower
# case, no accents. Other languages get the length rule alone.
_COMMON = frozenset(
    (
        # Spanish
        "para pero como cuando donde porque esto este esta estos estas esos esas aquel aquella algo nada todo toda "
        "todos todas mucho mucha muchos muchas poco poca bien pues bueno buena vale claro entonces tambien tampoco "
        "sobre entre desde hasta hacia segun durante mientras aunque ademas ahora luego antes despues siempre nunca "
        "solo cada otro otra otros otras mismo misma tener tengo tiene tienes tenemos tienen tenia hacer hago hace "
        "haces hacemos hacen hecho poder puedo puede puedes podemos pueden podria podrias podriamos estar estoy "
        "estamos estan estaba seria sera somos sois eres haber habia quiero quiere quieres queremos queria decir "
        "digo dice dices dime dame gustaria ejemplo creo mejor cual cuales quien quienes cuanto cuantos cuanta "
        "cuantas aqui alli nosotros vosotros ellos ellas usted ustedes vuestra vuestro nuestra nuestro tuyo suyo "
        "algun alguna alguno algunos algunas ningun ninguna ninguno gracias hola adios favor perfecto genial "
        "momento segundo verdad cosa cosas vamos saber sabes sabe mira oye "
        # English
        "that this these those with from have having will would could should about there their they them then "
        "than what when where which while because been being were your yours just like know think want need "
        "make made take took give gave come came does doing done some more most much many very really also only "
        "even well good okay yeah yes please thanks thank hello sorry right sure here into over after before "
        "again still back other another same such each every both either neither going gonna gotta something "
        "anything nothing everything someone anyone maybe actually basically"
    ).split()
)


def _fold(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word.casefold()) if unicodedata.category(c) != "Mn")


def call_words(text: str) -> list[str]:
    """The words of ``text`` worth listening for again, lower case, in order, once each."""
    words: dict[str, None] = {}
    for match in _WORD.finditer(text or ""):
        word = match.group().lower()
        if _fold(word) not in _COMMON:
            words[word] = None
    return list(words)


class CallTerms:
    """The words one call's caller has used, oldest use first."""

    def __init__(self) -> None:
        self._words: dict[str, None] = {}

    def note(self, text: str) -> None:
        """The caller said ``text``. A word said again counts as just said."""
        for word in call_words(text):
            self._words.pop(word, None)
            self._words[word] = None
        while len(self._words) > KEYTERMS_MAX:
            del self._words[next(iter(self._words))]

    def merged(self, keyterms: list[str]) -> list[str]:
        """``keyterms`` as given, then the latest words of the call that fit in the provider's limit.

        The application's phrases are never dropped for a word of the call, and
        a word that is already one of them is not repeated.
        """
        base = list(keyterms)
        room = KEYTERMS_MAX - len(base)
        if room <= 0:
            return base
        have = {_fold(term) for term in base}
        words = [word for word in self._words if _fold(word) not in have]
        return base + words[-room:]
