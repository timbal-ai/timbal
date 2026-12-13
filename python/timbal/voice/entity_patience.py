"""Opt-in patience while a caller is dictating an entity.

Transcript-only. No model, no NER service. The patterns are language-agnostic
(digits, single-letter spelling, ``@`` emails, mixed letter/digit codes), the
same classes AssemblyAI's entity-aware endpointing holds open and ElevenLabs
waits on with ``spelling_patience`` / ``turn_eagerness: patient``.

While the tail is one of those, the session holds the commit
(:attr:`CommitAction.HOLD`) for ``entity_patience_secs`` and, on Deepgram
Flux, asks the socket to suppress natural end-of-turn (``eot_threshold`` 1.0,
silence backstop = the patience window) and drops ``EagerEndOfTurn``. Deepgram's
own guidance is to leave eager off for dictation and to raise ``eot_threshold``
/ ``eot_timeout_ms`` when the caller pauses inside a number. A finished tail
(a word after the entity, a complete email, ``?`` / ``!``) commits immediately.
The patience window expiring also commits — one budget, not a second wait on
top of a Flux timeout that already elapsed.

Pipecat's shape, without its LLM marker: a short timeout when the turn looks
done, a long one while it does not (`FilterIncompleteUserTurnStrategies`
``incomplete_short_timeout`` / ``incomplete_long_timeout``, Smart Turn's
``stop_secs`` fallback). An existing HOLD (unfinished-phrase, audio incomplete)
is kept; only its timeout is raised when the tail is also an open entity.

Sources (semantics, not copied code):

* https://www.assemblyai.com/docs/streaming/turn-detection
* https://elevenlabs.io/docs/eleven-agents/customization/conversation-flow
* https://developers.deepgram.com/docs/flux/configure
* https://developers.deepgram.com/docs/flux/voice-agent-eager-eot
* https://deepgram.com/blog/turn-detection-voice-agents-silence-vad-semantic-models
* https://docs.pipecat.ai/api-reference/server/utilities/turn-management/filter-incomplete-turns
"""

from __future__ import annotations

import re
import unicodedata

from .turn_detection import (
    _HESITATION_TOKENS,
    CommitAction,
    CommitDecision,
    TurnState,
    _join_held,
    _normalize_spoken,
)

# AssemblyAI's max_accuracy ``max_turn_silence`` is 2560 ms: how long an entity
# that may still continue is held before the turn is forced closed. ElevenLabs
# ``spelling_patience: auto`` is the same idea with no published duration.
DEFAULT_ENTITY_PATIENCE_SECS = 2.5

# Flux: 1.0 suppresses natural EndOfTurn; only ``eot_timeout_ms`` closes the
# turn. That is the dictation setting (Deepgram Configure docs: account
# numbers, OTPs). Eager stays a local ignore — Configure cannot unset it.
FLUX_PATIENCE_EOT_THRESHOLD = 1.0

_EMAIL_DONE = re.compile(r"[^\s@]+@[^\s@]+\.[A-Za-z0-9]{2,}\Z")
_DIGIT_RUN = re.compile(r"\d+(?:[.\-/,]\d+)*\Z")
_CODE_RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]*\Z")
_TOKEN_RE = re.compile(r"\S+")
_HESITATION_TAIL = re.compile(r"([^\s,.;:!?]+)(?:[,.;:!?]+)?\s*$")

# Spoken digits. AssemblyAI holds formatted entities; callers say the digits
# as words, and Flux then commits words rather than numerals. English,
# Spanish and Catalan (on Scribe: Flux has no Catalan) are all in the set.
# One word is not enough (see ``entity_capture``): a sentence that merely
# ends in "one", "una" or "set" stays a normal turn. Catalan "u" (one) is
# left out: a lone "u" is also a spelled letter ("R U I").
_NUMBER_WORDS = frozenset(
    {
        "zero",
        "oh",
        "nought",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "cero",
        "uno",
        "una",
        "dos",
        "tres",
        "cuatro",
        "cinco",
        "seis",
        "siete",
        "ocho",
        "nueve",
        "dues",
        "quatre",
        "cinc",
        "sis",
        "set",
        "vuit",
        "nou",
    }
)

# Letter names that are not also everyday words ("a", "i", "de", "en",
# "te"). A single one of these opens a spelling hold. Bare letters still need
# two, so a sentence ending in "o" or "a" does not.
_LETTER_NAMES = frozenset(
    {
        "aitch",
        "zee",
        "wye",
        "jota",
        "hache",
        "ene",
        "efe",
        "ele",
        "eme",
        "eñe",
        "erre",
        "zeta",
        "uve",
        "ge",
        "ka",
        "cu",
    }
)
# Letter names that are also words: "ese" (Spanish "that": "Dame ese."), the
# names "Jay" / "Kay" / "Zed", "equis" ("equis cantidad"), and the pronoun "I"
# ("So do I."). They count toward a spelling of two letters ("ese ele") but
# never open one alone, after other words or not.
_WORD_LETTER_NAMES = frozenset({"ese", "jay", "kay", "zed", "equis"})
# Sayings that end on a letter name: "No entiendo ni jota." is not a spelling.
_LETTER_SAYINGS = frozenset({("ni", "jota")})
# "double" spells only with a letter or digit after it ("double u", "double
# five"). At the end of a sentence it is the word ("Make it a double.").
_DOUBLE = "double"


# Spoken numbers past nine (English, Spanish, Catalan): a number dictated in groups ("six one two, twenty-three")
# ends a group on them. Only for :func:`ends_in_number`; "once" and "deu" are words too, which costs that sentence
# an early end, never a cut.
_GROUP_NUMBER_WORDS = frozenset(
    {
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
        "thousand", "oh", "double", "triple",
        "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "dieciseis", "diecisiete", "dieciocho",
        "diecinueve", "veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa",
        "cien", "ciento", "mil",
        "deu", "onze", "dotze", "tretze", "catorze", "quinze", "setze", "disset", "divuit", "dinou", "vint",
        "trenta", "quaranta", "cinquanta", "seixanta", "setanta", "vuitanta", "noranta", "cent",
    }
)  # fmt: skip


def ends_in_number(text: str) -> bool:
    """The last word is a number (digits, or spoken: English, Spanish, Catalan, ``u`` included) or a lone letter.

    Wider than :func:`entity_capture`, which needs two digits and knows them up to nine: the first digit or letter
    of a code dictated one at a time ("My PIN is 4.", "The code is seven") and a group said as one number ("six
    one two, twenty") end a sentence too. A trailing filler does not hide it ("My PIN is 4, um."). For decisions
    that only ever wait longer on it.
    """
    raw = _strip_trailing_hesitation((text or "").strip())
    tokens = _TOKEN_RE.findall(raw)
    if not tokens:
        return False
    last = tokens[-1].strip(".,;:!?¿¡\"'()").lower()
    if not last:
        return False
    asked = raw.endswith(("?", "!"))
    if any(c.isdigit() for c in last):
        # Digits are dictated even with a rising tone ("My PIN is 4?"), not in a question that asks something
        # ("What's the status of order 1001?", "¿Dónde está el pedido 1001?").
        return not (asked and _opens_a_question(raw))
    if asked:
        return False  # "Which one?", "Is it seven?": asked, not dictated
    if not _number_word(last):
        return False
    # A number word is also a word ("The blue one.", "We're all set.", "Just once."): dictated when it stands alone
    # ("Six."), follows another number or letter ("six one two", "J O"), or what a number is said after ("The code
    # is seven", "telèfon: sis", "cuarenta y dos").
    if len(tokens) == 1:
        return True
    prev = tokens[-2].strip(".,;:!?¿¡\"'()").lower()
    return tokens[-2].endswith(":") or any(c.isdigit() for c in prev) or _number_word(prev) or prev in _NUMBER_CUES


# How a question opens: a question word or an auxiliary first. Only for :func:`ends_in_number`.
_QUESTION_OPENERS = frozenset(
    {
        "what", "what's", "whats", "where", "where's", "when", "which", "who", "whose", "how", "why", "is", "are",
        "was", "can", "could", "do", "does", "did", "will", "would", "have", "has", "may", "should",
        "qué", "que", "cuál", "cual", "cuándo", "dónde", "donde", "cómo", "como", "quién", "cuánto", "cuánta",
        "cuántos", "puede", "puedes", "podría", "hay", "tiene", "tienen", "está", "es",
        "què", "quin", "quina", "quan", "on", "com", "qui", "quant", "pot", "pots", "podria", "hi", "té", "teniu",
        "està",
    }
)  # fmt: skip


def _opens_a_question(text: str) -> bool:
    """The last sentence of ``text`` opens with a question word or an auxiliary ("What's…?", "¿Dónde…?")."""
    sentence = re.split(r"(?<=[.!?])\s+", text.strip())[-1]
    if sentence.startswith("¿"):
        return True
    tokens = _TOKEN_RE.findall(sentence)
    return bool(tokens) and tokens[0].strip(".,;:!?¿¡\"'()").lower() in _QUESTION_OPENERS


# What a number is said after. Only for :func:`ends_in_number`.
_NUMBER_CUES = frozenset(
    {
        "is", "are", "was", "es", "son", "era", "és", "són", "and", "y", "i", "number", "numbers", "pin", "code",
        "zip", "account", "phone", "extension", "digits", "número", "numero", "código", "cuenta", "teléfono",
        "extensión", "dígitos", "codi", "compte", "telèfon", "telefon", "dígits",
        # a date being given ("Third of March, nineteen")
        "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
        "november", "december", "enero", "febrero", "marzo", "mayo", "junio", "julio", "agosto", "septiembre",
        "setiembre", "octubre", "noviembre", "diciembre", "gener", "febrer", "març", "maig", "juny", "juliol",
        "agost", "setembre", "novembre", "desembre",
    }
)  # fmt: skip


def _number_word(token: str) -> bool:
    """A spoken digit or number, or a lone letter: "twenty-three", "vint-i-tres", "veintitrés", "u", "B"."""
    if len(token) == 1 or token == "u":
        return True
    parts = [p for p in token.replace("-", " ").split() if p]
    return any(
        p in _NUMBER_WORDS
        or p in _GROUP_NUMBER_WORDS
        or p.startswith(("veinti", "dieci"))
        or p.endswith(("ientos", "ientas", "cents", "centes"))  # "quinientos", "tres-cents"
        or p in ("million", "millions", "millón", "millones", "milió", "milions", "billion")
        for p in parts[-1:]
    )


def entity_capture(text: str) -> str | None:
    """``"digits"`` / ``"spelling"`` / ``"email"`` / ``"code"`` when ``text`` ends in an open entity.

    Digits include numerals and spoken number words (English and Spanish).
    Spelling includes a letter name ("jota", "aitch") or two bare letters.

    ``None`` when it does not: ordinary prose, a complete email, a trailing
    ``?`` or ``!``, or a number/code the caller has already left (a word
    follows it). A trailing ``.`` does not finish digits, spelling, or codes —
    callers and STT both use periods between groups (``J. O. H.``, ``415.555``).
    """
    raw = _strip_trailing_hesitation((text or "").strip())
    if not raw or raw.endswith(("?", "!")):
        return None
    tokens = _TOKEN_RE.findall(raw)
    if not tokens:
        return None

    if len(tokens) >= 2 and (_fold_token(tokens[-2]), _fold_token(tokens[-1])) in _LETTER_SAYINGS:
        return None

    email = _email_state(tokens[-1])
    if email == "done":
        return None
    if email == "open":
        return "email"

    digits = 0
    letters = 0
    letter_names = 0
    bare_letters = 0
    saw_code = False
    consumed = 0
    follower: str | None = None
    for tok in reversed(tokens):
        if _fold_token(tok) == _DOUBLE:
            # "double u" is a letter name, "double five" two digits. Nothing
            # spelled after it: the span ends here.
            if follower in ("letter", "letter_name", "word_letter"):
                letters += 1
                letter_names += 1
            elif follower == "digit":
                digits += 1
            else:
                break
            consumed += 1
            follower = "double"
            continue
        atom = _atom(tok)
        if atom is None:
            break
        kind, d, n_letters = atom
        digits += d
        letters += n_letters
        if kind == "letter_name":
            letter_names += 1
        elif kind == "letter":
            bare_letters += 1
        saw_code = saw_code or kind == "code"
        consumed += 1
        follower = kind
    if consumed == 0:
        return None
    if saw_code or (digits >= 1 and letters >= 1):
        return "code"
    if digits >= 2:
        return "digits"
    # A named letter ("jota", "aitch") is already a spelling. Two letters
    # ("J O", "ese ele") are too. One bare letter alone is a word ("a", "o").
    # A bare letter after other words is how providers write a spelled name
    # ("apellido J" for "jota"); a letter name that is also a word ("Dame
    # ese.", "So do I.") is not.
    if letter_names >= 1 or letters >= 2 or (bare_letters == 1 and letters == 1 and len(tokens) > consumed):
        return "spelling"
    return None


# A partial ending in one letter right after a space or comma, with nothing
# after it: the provider's caption of a word still being said ("order t",
# "Vámonos, v"), not a letter the caller spelled.
_GROWING_LETTER = re.compile(r"(?<=[\s,])[^\W\d_]\Z")


def entity_capture_partial(text: str) -> str | None:
    """:func:`entity_capture` for a caption that is still growing.

    The trailing letter of an unfinished word is ignored. A spelled sequence
    ("R U I") still counts from its earlier letters, and the committed text
    keeps the full rule, so "apellido J." still waits for the rest.
    """
    return entity_capture(_GROWING_LETTER.sub("", (text or "").rstrip()))


def apply_entity_patience(
    decision: CommitDecision,
    text: str,
    state: TurnState,
    *,
    enabled: bool,
    hold_secs: float,
    provider_patience_live: bool = False,
    waited_secs: float = 0.0,
) -> CommitDecision:
    """Raise a hold while ``decision`` still ends inside an entity.

    ``enabled=False`` returns ``decision`` unchanged. ``provider_patience_live``
    means Flux already applied the long silence budget to this audio, so an
    EndOfTurn of an open entity *is* the timeout and must start the turn
    instead of waiting again. A hold the detector asked for on its own
    (unfinished phrase, audio incomplete) is never released here.

    ``waited_secs`` is the silence already heard since the caller's last
    speech. The budget counts it: a commit that lands after the local
    endpointer's patience floor or the stale-partial rescue does not wait the
    whole window again (that doubled the pause after a dictated ID, ~5 s live
    on Nova). A detector's own hold keeps at least its own timeout.
    """
    if not enabled or decision.action is CommitAction.IGNORE:
        return decision

    original = (decision.text or text).strip()
    piece = original
    held = (state.active_user_text or "").strip() if state.holding else ""
    if held and not _contains_held(held, original):
        piece = _join_held(held, (text or original).strip())

    kind = entity_capture(piece)
    if kind is None:
        return _release(decision, original, piece, held)

    # Flux already waited out its patient silence: that is the timeout, also for a follow-up of a parked
    # fragment (``piece`` joins them). A hold the detector asked for stays one (its action is HOLD).
    if provider_patience_live and decision.action is CommitAction.NEW_TURN:
        return CommitDecision(
            action=CommitAction.NEW_TURN,
            text=piece,
            reason="entity_patience_provider_timeout",
        )
    # A continuation of a turn that is already being answered is the caller's
    # barge-in, not a dictation fragment parked before any reply. Leave it.
    if decision.action is CommitAction.CONTINUE_TURN and state.assistant_active and not state.holding:
        if piece == original:
            return decision
        return CommitDecision(action=CommitAction.CONTINUE_TURN, text=piece, reason=decision.reason)

    timeout = max(0.0, hold_secs - waited_secs)
    if decision.action is CommitAction.HOLD:
        own = decision.hold_timeout_secs
        timeout = hold_secs if own is None else max(own, timeout)
    reason = decision.reason if decision.action is CommitAction.HOLD else "entity_patience"
    return CommitDecision(
        action=CommitAction.HOLD,
        text=piece,
        reason=reason,
        hold_timeout_secs=timeout,
    )


def _release(decision: CommitDecision, original: str, piece: str, held: str) -> CommitDecision:
    if piece == original:
        return decision
    if decision.action is CommitAction.HOLD:
        return CommitDecision(
            action=CommitAction.HOLD,
            text=piece,
            reason=decision.reason,
            hold_timeout_secs=decision.hold_timeout_secs,
        )
    if decision.action is CommitAction.CONTINUE_TURN:
        return CommitDecision(action=CommitAction.CONTINUE_TURN, text=piece, reason=decision.reason)
    reason = "entity_patience_done" if held and entity_capture(held) else decision.reason
    return CommitDecision(action=CommitAction.NEW_TURN, text=piece, reason=reason)


def entity_capture_with_held(held: str | None, text: str, *, partial: bool = False) -> str | None:
    """:func:`entity_capture` of ``text`` read after a parked fragment ``held``.

    During a hold, Flux sends each new group as a turn of its own (``"seis"``, ``"Z"``): alone it is too
    short to be an entity, but it continues the number or spelling the hold is keeping open.
    ``partial`` reads ``text`` as a caption that is still growing (:func:`entity_capture_partial`).
    """
    capture = entity_capture_partial if partial else entity_capture
    held = (held or "").strip()
    # Only a held entity is continued: after "my number is" (an unfinished-phrase hold) a lone "y" or "a" is
    # the start of a sentence, not a spelled letter.
    if not held or not text or _contains_held(held, text) or entity_capture(held) is None:
        return capture(text) if text else None
    return capture(_join_held(held, text.strip()))


def repeats_held(held: str, partial: str) -> bool:
    """Whether ``partial`` is a caption of the parked fragment again (the same words, or a prefix of them, up to
    case, accents, punctuation and spacing), not new speech. After a Flux EndOfTurn the next group is a new, often shorter transcript: that is new."""
    h = _normalize_spoken(held)
    p = _normalize_spoken(partial)
    if not p or p == h or h.startswith(p):
        return True
    # The same caption with its digit groups written together ("612 345" / "612345").
    h, p = h.replace(" ", ""), p.replace(" ", "")
    return p == h or h.startswith(p)


def _contains_held(held: str, piece: str) -> bool:
    h = " ".join(held.split())
    p = " ".join(piece.split())
    return bool(h) and (p == h or p.startswith(h + " "))


def _strip_trailing_hesitation(text: str) -> str:
    """Drop trailing filled pauses so ``415 um`` is still an open number.

    Uses the same token set as turn detection. A hesitation-only utterance
    strips to empty and is not an entity (the detector already ignores it).
    """
    s = text.rstrip()
    while s:
        m = _HESITATION_TAIL.search(s)
        if m is None:
            break
        word = m.group(1).lower().strip("'")
        if word not in _HESITATION_TOKENS:
            break
        s = s[: m.start()].rstrip(" ,;:")
    return s


def _email_state(token: str) -> str | None:
    core = token.strip().strip(".,;:<>\"'()[]")
    if "@" not in core:
        return None
    if _EMAIL_DONE.fullmatch(core):
        return "done"
    return "open"


def _fold_token(token: str) -> str:
    core = token.strip().strip(".,;:|#*_/\"'")
    decomposed = unicodedata.normalize("NFKD", core)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _atom(token: str) -> tuple[str, int, int] | None:
    """``(kind, n_digits, n_letters)`` or ``None`` when the token ends the span."""
    core = token.strip().strip(".,;:|#*_/")
    if not core or "@" in core:
        return None
    if _DIGIT_RUN.fullmatch(core):
        return ("digit", sum(c.isdigit() for c in core), 0)
    folded = _fold_token(core)
    if folded in _NUMBER_WORDS:
        return ("digit", 1, 0)
    if folded in _LETTER_NAMES:
        return ("letter_name", 0, 1)
    if folded in _WORD_LETTER_NAMES or core == "I":
        return ("word_letter", 0, 1)
    if len(core) == 1 and core.isalpha():
        return ("letter", 0, 1)
    if _CODE_RUN.fullmatch(core) and any(c.isalpha() for c in core) and any(c.isdigit() for c in core):
        return ("code", sum(c.isdigit() for c in core), sum(c.isalpha() for c in core))
    return None
