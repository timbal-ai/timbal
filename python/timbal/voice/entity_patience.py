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
    _ends_in_cut_off_word,
    _is_cumulative,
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

# Numbers said as tens, hundreds or thousands ("forty five", "seiscientos doce", "mil novecientos"). Each counts as
# one spoken digit, so one alone ("Twenty.", "Once.") is not a dictation either. Catalan writes compounds with
# hyphens ("vint-i-tres", "tres-cents"): each part counts (see ``_atom``).
_GROUP_NUMBER_WORDS = frozenset(
    {
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
        "thousand",
        "diez", "once", "doce", "trece", "catorce", "quince", "dieciseis", "diecisiete", "dieciocho", "diecinueve",
        "veinte", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa", "cien", "ciento",
        "doscientos", "doscientas", "trescientos", "trescientas", "cuatrocientos", "cuatrocientas", "quinientos",
        "quinientas", "seiscientos", "seiscientas", "setecientos", "setecientas", "ochocientos", "ochocientas",
        "novecientos", "novecientas", "mil",
        "deu", "onze", "dotze", "tretze", "catorze", "quinze", "setze", "disset", "divuit", "dinou", "vint",
        "trenta", "quaranta", "cinquanta", "seixanta", "setanta", "vuitanta", "noranta",
    }
)  # fmt: skip
# Catalan hundreds only inside a compound ("tres-cents", "nou-centes"): alone, "cents" is money.
_COMPOUND_NUMBER_PARTS = frozenset({"cent", "cents", "centes"})
# "veintitrés", "dieciséis": one word in Spanish.
_GROUP_NUMBER_PREFIXES = ("veinti", "dieci")
# "Cuarenta y cinco", "thirty and five", "trenta-i-u": a joining word between two number words is part of the number.
_NUMBER_JOINERS = frozenset({"y", "i", "and"})
# The words a joining word may follow: "cuarenta y cinco", "trenta i u", "a hundred and five". After any other number
# it is a list or a range ("between one and two", "seven and nine").
_JOINER_HEADS = {
    "and": frozenset({"hundred", "thousand"}),
    "y": frozenset({"treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"}),
    "i": frozenset({"vint", "trenta", "quaranta", "cinquanta", "seixanta", "setanta", "vuitanta", "noranta"}),
}
# Whole words that also begin a number word ("on" -> "one", "sí" -> "six"): never read as one cut off without a
# hyphen. Accents kept: "se" (a clitic, never last) is a cut "seis"/"set"; "sé" (I know) is a word.
_WORDS_NOT_CUT = frozenset({"si", "sí", "sé", "no", "on", "for", "do", "vi", "él", "fort"})
_NUMBER_WORD_FORMS = _NUMBER_WORDS | _GROUP_NUMBER_WORDS


def _number_word(folded: str) -> bool:
    return folded in _NUMBER_WORD_FORMS or (folded.startswith(_GROUP_NUMBER_PREFIXES) and len(folded) > 5)


def _cut_number_word(token: str) -> bool:
    """``token`` is the start of a number word the provider cut off ("se" for "set", "cuar" for "cuarenta")."""
    folded = _fold_token(token)
    return (
        len(folded) >= 2
        and folded.isalpha()
        and not _number_word(folded)
        and any(w.startswith(folded) and len(w) > len(folded) for w in _NUMBER_WORD_FORMS)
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
_SPOKEN_GROUP_WORDS = frozenset(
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
    if not _dictated_word(last):
        return False
    # A number word is also a word ("The blue one.", "We're all set.", "Just once."): dictated when it stands alone
    # ("Six."), follows another number or letter ("six one two", "J O"), or what a number is said after ("The code
    # is seven", "telèfon: sis", "cuarenta y dos").
    if len(tokens) == 1:
        return True
    prev = tokens[-2].strip(".,;:!?¿¡\"'()").lower()
    return tokens[-2].endswith(":") or any(c.isdigit() for c in prev) or _dictated_word(prev) or prev in _NUMBER_CUES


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


def _dictated_word(token: str) -> bool:
    """A spoken digit or number, or a lone letter: "twenty-three", "vint-i-tres", "veintitrés", "u", "B"."""
    if len(token) == 1 or token == "u":
        return True
    parts = [p for p in token.replace("-", " ").split() if p]
    return any(
        p in _NUMBER_WORDS
        or p in _SPOKEN_GROUP_WORDS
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

    kind = _span_kind(tokens)
    if kind is not None:
        return kind
    # A commit the provider made in the middle of a word ("…cinc, sis-", "…cinc, se"): the caller is saying the
    # next group. The cut word is the last thing in the transcript, with no punctuation and no filler after it, or
    # a hyphen; it counts only when the words before it are a number of their own ("ese ele" is a spelling, though
    # "ele" begins "eleven"), a joining word left before it included ("cuarenta y ci").
    said = (text or "").strip()
    last = tokens[-1]
    hyphen = said.endswith(("-", "–", "—"))
    cut_off = hyphen or (said == raw and said[-1:].isalnum() and last.casefold() not in _WORDS_NOT_CUT)
    stem = last.rstrip("-–—")
    # Cut inside a Catalan compound ("vint-i-", "quaranta-ci"): its finished parts are the number said so far.
    head = _compound_head(stem) if cut_off else None
    if head is not None:
        kind = _span_kind([*tokens[:-1], head])
        return kind if kind in ("digits", "code") else None
    if len(tokens) >= 2 and cut_off and _cut_number_word(stem):
        before = tokens[:-1]
        if len(before) >= 2 and _fold_token(before[-1]) in _NUMBER_JOINERS:
            before = before[:-1]
        kind = _span_kind(before)
        return kind if kind in ("digits", "code") else None
    return None


def _compound_head(stem: str) -> str | None:
    """The finished number of a compound cut in its last part ("vint-i" -> "vint", "quaranta-ci" -> "quaranta")."""
    parts = _fold_token(stem).split("-")
    if len(parts) < 2:
        return None
    *done, tail = parts
    if not tail or not (tail in _NUMBER_JOINERS or _cut_number_word(tail)):
        return None
    while done and done[-1] in _NUMBER_JOINERS:
        done.pop()
    if not done or not all(_number_word(p) or p in _NUMBER_JOINERS or p in _COMPOUND_NUMBER_PARTS for p in done):
        return None
    return "-".join(done)


def _span_kind(tokens: list[str]) -> str | None:
    """What the entity span at the end of ``tokens`` is, if any (see :func:`entity_capture`)."""
    digits = 0
    letters = 0
    letter_names = 0
    bare_letters = 0
    saw_code = False
    consumed = 0
    follower: str | None = None
    for i in range(len(tokens) - 1, -1, -1):
        tok = tokens[i]
        if (
            follower in ("digit", "group")
            and _fold_token(tok) in _NUMBER_JOINERS
            and i > 0
            and _fold_token(tokens[i - 1].strip(".,;:")) in _JOINER_HEADS[_fold_token(tok)]
        ):
            consumed += 1  # "cuarenta y cinco": the joining word is part of the number
            continue
        if follower == "group" and _fold_token(tok) in ("a", "an"):
            # "a hundred": the article of the number, not a spelled letter. The span ends with it: in Spanish and
            # Catalan "a" is "to" ("de diez a doce"), a range.
            consumed += 1
            break
        if _fold_token(tok) == _DOUBLE:
            # "double u" is a letter name, "double five" two digits. Nothing
            # spelled after it: the span ends here.
            if follower in ("letter", "letter_name", "word_letter"):
                letters += 1
                letter_names += 1
            elif follower in ("digit", "group"):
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
        if kind == "digit" and any(
            part in _GROUP_NUMBER_WORDS for part in _fold_token(tok.strip().rstrip("-–—")).split("-")
        ):
            follower = "group"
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


_PHONE_CUE = re.compile(r"\b(?:phone|telephone|mobile|telefono|telefon|movil|mobil)\b")
_CODE_CUE = re.compile(r"\b(?:pin|otp|code|codigo|codi|order|pedido|comanda|reference|referencia|id)\b")
_SIX_DIGITS = re.compile(r"(?<!\w)([0-9]{3}) ?([0-9]{3})$")


def _phone_fragment(text: str, state: TurnState) -> bool:
    """Two groups of three in a phone exchange. Never infer a phone from a bare PIN."""
    words = _normalize_spoken(text)
    match = _SIX_DIGITS.search(words)
    if not match:
        return False
    lead = words[: match.start()].strip()
    if any(ch.isdigit() for ch in lead) or _CODE_CUE.search(lead):
        return False
    if _PHONE_CUE.search(lead):
        return True
    question = _normalize_spoken(state.assistant_text) if state.assistant_asked else ""
    if _CODE_CUE.search(question):
        return False
    if _PHONE_CUE.search(question):
        return True
    # Some callers volunteer a trunk prefix after a short introduction.
    return match[1].startswith("0") and bool(re.fullmatch(r"(?:(?:vale|ok|okay|si) )?(?:es|it is|it's)", lead))


def apply_entity_patience(
    decision: CommitDecision,
    text: str,
    state: TurnState,
    *,
    enabled: bool,
    hold_secs: float,
    provider_patience_live: bool = False,
    waited_secs: float = 0.0,
    phone_fragment_grace_secs: float = 0.0,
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
    # A late provider final can leave too little time for the third group.
    # Only give back time already charged. Never restart an expired hold,
    # extend a repeated caption, or add time after Flux already waited.
    if (
        phone_fragment_grace_secs
        and kind == "digits"
        and 0 < timeout < hold_secs
        and not provider_patience_live
        and not (held and repeats_held(held, piece))
        and _phone_fragment(piece, state)
    ):
        timeout = min(hold_secs, timeout + phone_fragment_grace_secs)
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
    # A detector can finish the stem ("deli-" → "delivery") and remove
    # the dash. Only relax the exact prefix check for an explicit cutoff.
    if _ends_in_cut_off_word(held) and _is_cumulative(held, piece):
        return True
    h = " ".join(held.split())
    p = " ".join(piece.split())
    return bool(h) and (p == h or p.startswith(h + " "))


# Words a caller fills a pause with after a comma ("seis uno dos, este…", "612, o sea", "six one two, like"). Words
# too ("Bueno." is an answer), so only here, after a comma, and never as a commit of their own.
_COMMA_FILLERS = frozenset(
    {"este", "esto", "o sea", "pues", "bueno", "a ver", "doncs", "be", "like", "you know", "i mean", "well", "so"}
)
_COMMA_TAIL = re.compile(r",\s*([^,]+?)[\s.,;:…]*$")


def _strip_trailing_hesitation(text: str) -> str:
    """Drop trailing filled pauses so ``415 um`` is still an open number.

    Uses the same token set as turn detection, plus ``_COMMA_FILLERS`` after a
    comma. A hesitation-only utterance strips to empty and is not an entity
    (the detector already ignores it).
    """
    s = text.rstrip()
    while s:
        m = _HESITATION_TAIL.search(s)
        if m is not None and m.group(1).lower().strip("'") in _HESITATION_TOKENS:
            s = s[: m.start()].rstrip(" ,;:")
            continue
        m = _COMMA_TAIL.search(s)
        if m is not None and _normalize_spoken(m.group(1)) in _COMMA_FILLERS:
            s = s[: m.start()].rstrip(" ,;:")
            continue
        break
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
    # A trailing hyphen is a word the provider cut off ("6-", "sis-"): read what was said of it.
    core = token.strip().strip(".,;:|#*_/").rstrip("-–—")
    if not core or "@" in core:
        return None
    if _DIGIT_RUN.fullmatch(core):
        return ("digit", sum(c.isdigit() for c in core), 0)
    folded = _fold_token(core)
    if _number_word(folded):
        return ("digit", 1, 0)
    # "vint-i-tres", "tres-cents", "twenty-five": every part a number word (or the joining "i"). Each counts, as
    # "twenty five" and "seiscientos doce" do: a group said whole while dictating.
    parts = [p for p in folded.split("-") if p]
    numeric = [p for p in parts if _number_word(p) or p in _COMPOUND_NUMBER_PARTS]
    # "fifty-fifty" is an idiom, not a number.
    if (
        len(parts) >= 2
        and all(p in numeric or p in _NUMBER_JOINERS for p in parts)
        and parts[-1] in numeric
        and len(set(parts)) > 1
    ):
        return ("digit", len(numeric), 0)
    if folded in _LETTER_NAMES:
        return ("letter_name", 0, 1)
    if folded in _WORD_LETTER_NAMES or core == "I":
        return ("word_letter", 0, 1)
    if len(core) == 1 and core.isalpha():
        return ("letter", 0, 1)
    if _CODE_RUN.fullmatch(core) and any(c.isalpha() for c in core) and any(c.isdigit() for c in core):
        return ("code", sum(c.isdigit() for c in core), sum(c.isalpha() for c in core))
    return None
