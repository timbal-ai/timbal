"""How the voice model of the Live pipeline is told which language, and which variety of it, to speak."""

from __future__ import annotations

from .language import _LANGUAGE_NAMES as _REPLY_NAMES

# Language codes the playground / STT config use → names for the prompt rule.
# GPT-Live has no language parameter: the docs' recipe is a prompt line, and
# an opener append that states the language explicitly.
_LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "ca": "Catalan",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "pl": "Polish",
    "sv": "Swedish",
    "da": "Danish",
    "no": "Norwegian",
    "fi": "Finnish",
    "ru": "Russian",
    "uk": "Ukrainian",
    "tr": "Turkish",
    "ar": "Arabic",
    "he": "Hebrew",
    "hi": "Hindi",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "el": "Greek",
    "cs": "Czech",
    "ro": "Romanian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "vi": "Vietnamese",
    "th": "Thai",
    "tl": "Filipino",
}


# Region subtags worth a line of their own. GPT-Live picks an accent from the
# voice and from how its instructions read, so "Speak Spanish" alone gives a
# Latin American accent on most voices: the variety has to be named.
_LANGUAGE_VARIANTS = {
    ("es", "es"): "Spain (Castilian Spanish)",
    ("es", "mx"): "Mexico (Mexican Spanish)",
    ("es", "ar"): "Argentina (Rioplatense Spanish)",
    ("es", "co"): "Colombia (Colombian Spanish)",
    ("es", "cl"): "Chile (Chilean Spanish)",
    ("es", "us"): "the United States (US Spanish)",
    ("es", "419"): "Latin America (neutral Latin American Spanish)",
    ("en", "us"): "the United States (American English)",
    ("en", "gb"): "the United Kingdom (British English)",
    ("en", "au"): "Australia (Australian English)",
    ("en", "ie"): "Ireland (Irish English)",
    ("en", "in"): "India (Indian English)",
    ("en", "ca"): "Canada (Canadian English)",
    ("pt", "br"): "Brazil (Brazilian Portuguese)",
    ("pt", "pt"): "Portugal (European Portuguese)",
    ("fr", "fr"): "France (Metropolitan French)",
    ("fr", "ca"): "Canada (Québec French)",
    ("fr", "be"): "Belgium (Belgian French)",
    ("de", "at"): "Austria (Austrian German)",
    ("de", "ch"): "Switzerland (Swiss Standard German)",
    ("nl", "be"): "Belgium (Flemish)",
    ("zh", "cn"): "Mainland China (Mandarin)",
    ("zh", "tw"): "Taiwan (Taiwanese Mandarin)",
    ("ar", "eg"): "Egypt (Egyptian Arabic)",
    ("ar", "sa"): "Saudi Arabia (Saudi Arabic)",
}


def live_language_name(code: str | None) -> str | None:
    """``"es"`` / ``"es-ES"`` → ``"Spanish"``; an unknown code is used verbatim; ``None``/auto → None."""
    if not code:
        return None
    c = code.strip()
    if not c or c.lower() in ("auto", "multi", "follow"):
        return None
    key = c.lower().replace("_", "-").split("-")[0]
    return _LANGUAGE_NAMES.get(key) or _REPLY_NAMES.get(key, c)


def live_language_variant(code: str | None) -> str | None:
    """``"es-ES"`` → ``"Spain (Castilian Spanish)"``; no region, or one not listed → None."""
    parts = (code or "").strip().lower().replace("_", "-").split("-")
    if len(parts) < 2:
        return None
    # The region is the last 2-letter or 3-digit subtag ("zh-Hans-CN" → "cn").
    region = next(
        (p for p in reversed(parts[1:]) if (len(p) == 2 and p.isalpha()) or (len(p) == 3 and p.isdigit())), ""
    )
    return _LANGUAGE_VARIANTS.get((parts[0], region))


def live_language_rule(code: str | None) -> str | None:
    """The prompt sentence(s) that pin language and variety, or None when unset."""
    lang = live_language_name(code)
    if not lang:
        return None
    rule = f"Speak {lang} unless the user asks to switch."
    variant = live_language_variant(code)
    if variant:
        rule += f" Use the accent, vocabulary and expressions of {variant}, never another variety."
    return rule
