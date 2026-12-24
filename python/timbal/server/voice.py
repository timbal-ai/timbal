"""Voice routes — browser-based voice session over WebSocket.

Serves ``GET /voice`` (HTML) and ``/voice/ws`` for the same runnable as ``/run``.
Defaults come from :func:`default_voice_config_from_env` and optional
``runnable.voice_config`` (dict, callable, or :class:`VoiceConfig`); the client
can override allowlisted keys with a JSON first message on the socket.

Heavy imports (``VoiceSession``, ElevenLabs) load on first WebSocket connection
only — ``timbal.voice.config`` itself is import-light.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import time
from contextlib import aclosing, suppress
from pathlib import Path
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import ValidationError

from .. import __version__ as timbal_version
from .._slots import dump_value
from ..voice.ambience import PRESETS as AMBIENT_PRESETS
from ..voice.ambience import ensure_ambient_source
from ..voice.config import (
    DEFAULT_VOICE_ID,
    AdaptiveTempoConfig,
    AmbientAudioConfig,
    AudioTagsConfig,
    BackchannelConfig,
    FillerConfig,
    GreetingConfig,
    HesitationConfig,
    RecordingConfig,
    UserIdleConfig,
    VoiceConfig,
    VoiceEventsConfig,
    greeting_for_direction,
    omit_empty_voice_blocks,
)
from ..voice.prompt import LIVE_TOOL_LIMIT, live_tool_line
from .capacity import acquire_session_slot, release_session_slot

logger = structlog.get_logger("timbal.server.voice")

router = APIRouter(prefix="/voice", tags=["voice"])

_HTML_PATH = Path(__file__).parent / "voice.html"


def default_voice_config_from_env() -> VoiceConfig:
    """:class:`VoiceConfig` defaults, with env overrides where set."""
    kwargs: dict[str, Any] = {}
    if v := os.environ.get("TIMBAL_STT_PROVIDER"):
        kwargs["stt_provider"] = v
    if v := os.environ.get("TIMBAL_STT_MODEL"):
        kwargs["stt_model"] = v
    if v := os.environ.get("TIMBAL_TTS_MODEL"):
        kwargs["tts_model"] = v
    if v := os.environ.get("ELEVENLABS_VOICE_ID") or os.environ.get("TIMBAL_VOICE_ID"):
        kwargs["voice"] = v
    if v := os.environ.get("TIMBAL_VOICE_LANGUAGE"):
        kwargs["language"] = v
    # Plain text only: the env channel cannot express the rest of
    # GreetingConfig, and a fixed opener is the path worth having here (the
    # platform injects the line it wants a deployed number answered with).
    if v := os.environ.get("TIMBAL_VOICE_GREETING"):
        kwargs["greeting"] = v
    if v := os.environ.get("TIMBAL_VOICE_AMBIENT_SOURCE"):
        kwargs["ambient"] = {"source": v}
        if vol := os.environ.get("TIMBAL_VOICE_AMBIENT_VOLUME"):
            kwargs["ambient"]["volume"] = vol
    filler: dict[str, Any] = {}
    if v := os.environ.get("TIMBAL_VOICE_FILLER_SYSTEM_PROMPT"):
        filler["system_prompt"] = v
    if v := os.environ.get("TIMBAL_VOICE_FILLER_MODEL"):
        filler["model"] = v
    if v := os.environ.get("TIMBAL_VOICE_FILLER_DELAY_SECS"):
        filler["delay_secs"] = v
    if v := os.environ.get("TIMBAL_VOICE_FILLER_REPEAT_SECS"):
        filler["repeat_secs"] = v
    if v := os.environ.get("TIMBAL_VOICE_FILLER_THINK_DELAY_SECS"):
        filler["think_delay_secs"] = v
    if v := os.environ.get("TIMBAL_VOICE_FILLER_SOFT_TIMEOUT_SECS"):
        # "-1" is the disabled sentinel (ElevenLabs). It must not count as a
        # detail var: a lone disable would otherwise turn the classic filler on.
        if v.strip() not in ("-1", "-1.0"):
            filler["soft_timeout_secs"] = v
    if v := os.environ.get("TIMBAL_VOICE_FILLER_MESSAGE"):
        filler["message"] = v
    # TIMBAL_VOICE_FILLER=1 enables with defaults; any detail var implies it.
    enabled = os.environ.get("TIMBAL_VOICE_FILLER", "").strip().lower()
    if enabled in ("1", "true", "yes", "on") or (filler and enabled not in ("0", "false", "no", "off")):
        kwargs["filler"] = {"enabled": True, **filler}
    return VoiceConfig(**kwargs)


def _recording_config_from_env() -> dict[str, Any]:
    """Recording knobs the platform injects as env vars.

    Deliberately *not* part of :func:`default_voice_config_from_env`: that
    runs once at server boot, while serverless session boxes can be
    CRIU-restored from a warm snapshot with env arriving at restore time.
    Recording env must therefore be read per session (call sites are in
    :func:`build_voice_session`).
    """
    cfg: dict[str, Any] = {}
    if recording_dir := os.environ.get("TIMBAL_VOICE_RECORDING_DIR"):
        cfg["dir"] = recording_dir
    if layout := os.environ.get("TIMBAL_VOICE_RECORDING_LAYOUT"):
        cfg["layout"] = layout
    if bitrate := os.environ.get("TIMBAL_VOICE_RECORDING_BITRATE_KBPS"):
        cfg["bitrate_kbps"] = bitrate
    return cfg


# Platform identity env → manifest ``meta`` keys. Makes recording files
# self-describing for sweeper ingest and crash recovery (platform ask).
_RECORDING_IDENTITY_ENV = (
    ("TIMBAL_ORG_ID", "org_id"),
    ("TIMBAL_PROJECT_ID", "project_id"),
    ("TIMBAL_PROJECT_ENV_ID", "project_env_id"),
    ("TIMBAL_APP_ID", "app_id"),
    ("TIMBAL_PROJECT_REV", "project_rev"),
)


def _normalize_declared_voice_config(runnable: Any) -> dict[str, Any] | None:
    """``runnable.voice_config`` as the sparse dict the agent actually set.

    Accepts a dict, a zero-arg callable returning one, or a ``VoiceConfig``
    (dumped by ``model_fields_set`` so defaults the agent never touched do not
    masquerade as choices). ``None`` when the runnable declares nothing.

    Nested ``filler`` / ``greeting`` / ``ambient`` come back as sparse dicts
    whichever way the agent spelled them — a model instance inside a plain
    dict is as common as a ``VoiceConfig`` — so every consumer
    (:func:`merge_voice_config`, :func:`declared_voice_config`) sees one shape.
    """
    vc = getattr(runnable, "voice_config", None)
    if callable(vc):
        vc = vc()
    if isinstance(vc, VoiceConfig):
        # Top-level ``include`` dumps nested models in full (unset fields and
        # all); put the instances back so the sparse redo below applies to
        # them exactly as it does to instances the agent placed in a dict.
        dumped = vc.model_dump(include=vc.model_fields_set)
        for key, _ in _SPARSE_NESTED:
            if key in dumped:
                dumped[key] = getattr(vc, key)
        vc = dumped
    if not isinstance(vc, dict):
        return None
    out = omit_empty_voice_blocks(vc)
    for key, model_type in _SPARSE_NESTED:
        nested = out.get(key)
        if isinstance(nested, model_type):
            out[key] = nested.model_dump(include=nested.model_fields_set)
    return out


#: Nested ``VoiceConfig`` blocks that are re-dumped by ``model_fields_set`` so a
#: default the agent never touched is not reported (or merged) as a choice.
_SPARSE_NESTED: tuple[tuple[str, type], ...] = (
    ("filler", FillerConfig),
    ("hesitation", HesitationConfig),
    ("audio_tags", AudioTagsConfig),
    ("adaptive_tempo", AdaptiveTempoConfig),
    ("backchannel", BackchannelConfig),
    ("greeting", GreetingConfig),
    ("outbound_greeting", GreetingConfig),
    ("user_idle", UserIdleConfig),
    ("ambient", AmbientAudioConfig),
    ("events", VoiceEventsConfig),
)


#: ``VoiceConfig`` keys that stay on this box when the config is served over
#: HTTP (:func:`declared_voice_config`). ``recording`` carries a directory and
#: an ``on_saved`` callable — this process's business, never a remote media
#: host's. ``ambient`` is handled separately: a *preset* name is portable (the
#: remote host fetches the same CDN asset), a file path is not.
_VOICE_CONFIG_SERVER_ONLY = frozenset({"recording"})


def _portable_ambient(block: Any) -> dict[str, Any] | None:
    """The agent's ``ambient`` block if a remote media host can honour it.

    Only a preset name travels — a file path names something on *this* box's
    disk, and the first PSTN call on platform media showed why this matters
    the other way too: withholding ``ambient`` wholesale meant an agent that
    asked for the café bed got silence behind its voice.
    """
    if isinstance(block, AmbientAudioConfig):
        block = block.model_dump(include=block.model_fields_set)
    if not isinstance(block, dict):
        return None
    source = block.get("source")
    if not isinstance(source, str) or source.strip().lower() not in AMBIENT_PRESETS:
        return None
    out: dict[str, Any] = {"source": source.strip().lower()}
    if isinstance(block.get("volume"), (int, float)) and not isinstance(block["volume"], bool):
        out["volume"] = float(block["volume"])
    return out


_DROP = object()


def _json_safe(value: Any) -> Any:
    """Keep JSON scalars / lists / dicts; drop everything else (callables,
    ``TestModel`` instances, ``TurnDetector`` factories, …)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        out = [_json_safe(v) for v in value]
        return [v for v in out if v is not _DROP]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                continue
            sv = _json_safe(v)
            if sv is not _DROP:
                out[k] = sv
        return out
    return _DROP


def declared_voice_config(runnable: Any) -> dict[str, Any]:
    """What ``runnable.voice_config`` says, JSON-safe, minus server-only keys.

    This is the wire form for ``GET /voice_config``: a host that runs the
    media session *for* this agent elsewhere (a platform sidecar joining the
    room on the agent's behalf) needs the agent's own opener, language, voice
    and turn policy — and must not inherit this box's env defaults, which is
    why the result is sparse (declared keys only) rather than the merged
    :class:`VoiceConfig`. Nested ``filler`` / ``greeting`` lose their ``model``
    unless it is a plain ``"provider/model"`` string; ``ambient`` travels only
    as a preset name (see :func:`_portable_ambient`).
    """
    vc = _normalize_declared_voice_config(runnable)
    if not vc:
        return {}
    ambient = _portable_ambient(vc.get("ambient"))
    out = _json_safe({k: v for k, v in vc.items() if k not in _VOICE_CONFIG_SERVER_ONLY and k != "ambient"})
    if out is _DROP:
        return {}
    if ambient is not None:
        out["ambient"] = ambient
    for nested in ("filler", "greeting", "outbound_greeting", "user_idle"):
        block = out.get(nested)
        if isinstance(block, dict) and "model" in block and not isinstance(block["model"], str):
            block.pop("model")
    if "turn_detector" in out and not isinstance(out["turn_detector"], str):
        out.pop("turn_detector")
    if "model" in out and not isinstance(out["model"], str):
        out.pop("model")
    return out


def merge_voice_config(runnable: Any) -> VoiceConfig:
    """Env defaults, then optional ``runnable.voice_config`` (dict, callable, or ``VoiceConfig``).

    Validated strictly: an unknown key or bad value raises at server boot
    instead of silently falling back to defaults on the first call.
    """
    base = default_voice_config_from_env()
    vc = _normalize_declared_voice_config(runnable)
    if vc is None:
        return base
    skip = frozenset({"stt_extra", "tts_extra", "filler", "greeting", "outbound_greeting"})
    data = {
        # ``outbound_greeting`` is tri-state and read via ``model_fields_set``
        # (unset → inherit ``greeting``; ``""`` → silence; block → opener), so it
        # must only be present here when the agent actually declared it — a
        # dumped ``None`` from the env base would read as "declared: silence".
        **base.model_dump(exclude={"outbound_greeting"}),
        # An explicit None disables keypad turns. Omitting the setting inherits the default.
        **{k: v for k, v in vc.items() if k not in skip and (v is not None or k == "dtmf_timeout_secs")},
    }
    # An empty selector means inherit, not "disable speech". Keep the
    # operator's configured voice before falling back to a provider default.
    if isinstance(data.get("voice"), str) and not data["voice"].strip():
        data["voice"] = base.voice
    if "outbound_greeting" in vc:
        data["outbound_greeting"] = vc["outbound_greeting"]
    if isinstance(vc.get("stt_extra"), dict):
        data["stt_extra"] = {**base.stt_extra, **vc["stt_extra"]}
    if isinstance(vc.get("tts_extra"), dict):
        data["tts_extra"] = {**base.tts_extra, **vc["tts_extra"]}
    # ``filler`` / ``greeting`` arrive as sparse dicts (or ``None`` / ``""``)
    # from the normalizer, however the agent spelled them.
    filler = vc.get("filler")
    if isinstance(filler, dict):
        base_filler = base.filler.model_dump(include=base.filler.model_fields_set) if base.filler else {}
        data["filler"] = {**base_filler, **filler}
    elif filler is not None:
        data["filler"] = filler
    greeting = vc.get("greeting")
    if isinstance(greeting, dict):
        # Same deep merge as filler: an agent tweaking ``delay_ms`` must not drop
        # the text TIMBAL_VOICE_GREETING supplied (and lose the whole opener to a
        # "needs text or instructions" boot failure).
        base_greeting = base.greeting.model_dump(include=base.greeting.model_fields_set) if base.greeting else {}
        data["greeting"] = {**base_greeting, **greeting}
    elif greeting is not None:
        # Includes ``""``, which the field validator reads as "no opener" — how
        # an agent switches off one the environment configured.
        data["greeting"] = greeting
    return VoiceConfig(**data)


# Keys a browser may override via the WS/RTC hello. Everything else —
# ``recording`` above all — is server policy. ``turn_detector`` is negotiated
# separately in :func:`select_turn_detector_spec` (mode names only, never
# callables). ``model`` is deliberately client-settable for the playground
# model picker; trim this set in deployments where the client is untrusted.
CLIENT_SETTABLE_VOICE_FIELDS = frozenset(
    {
        "pipeline",
        "live_voice",
        "live_speech_eagerness",
        # The voice model's conversational prompt (≤16k tokens server-side).
        # Same trust level as ``model``: the playground edits it live.
        "live_instructions",
        "stt_provider",
        "stt_model",
        "tts_provider",
        "tts_model",
        "voice",
        "language",
        "reply_language",
        "sample_rate",
        "encoding",
        "stt_extra",
        "tts_extra",
        "vad_endpointing",
        "predict_during_speech",
        "model",
        "tool_beat_secs",
        "max_tts_pause_secs",
        "tts_quiet_dbfs",
        "tts_tempo",
        "hangup_grace_secs",
        "turn_timeout_secs",
        "turn_timeout_fallback",
        "filler",
        # Per-call opener: the telephony webhook's <Parameter name="greeting"> and
        # the LiveKit hello both arrive through this allowlist, and "what this call
        # opens with" is per-call by nature (an outbound campaign sets it per dial).
        "greeting",
        "outbound_greeting",
        # Silence policy is per-call tuning too (a voicemail-heavy campaign wants a
        # short hang-up; a support line wants patient re-engagement).
        "user_idle",
        # Dictation / spelling. Off unless the agent or this call turns it on.
        "entity_patience",
        "entity_patience_secs",
    }
)

#: Transport keys and pipeline-specific aliases, not ``VoiceConfig`` fields.
_HELLO_ONLY_KEYS = frozenset(
    {"turn_detector", "call_context", "parent_id", "direction", "live_language", "cascaded_language"}
)


def client_call_direction(config: dict[str, Any]) -> str | None:
    """``"inbound"`` / ``"outbound"`` from the hello, or ``None`` when unsaid.

    The session never knows who placed the call; the host that did tells it
    here so :func:`greeting_for_direction` can pick the opener. On telephony
    that host is the webhook / dial that minted the client config; in the
    playground it is the browser, simulating either side. It selects between
    two openers the agent already declared, nothing more — so unlike
    ``call_context`` it needs no gate.
    """
    raw = config.get("direction")
    if not isinstance(raw, str):
        return None
    d = raw.strip().lower()
    if d in ("inbound", "outbound"):
        return d
    if d:
        logger.info("voice_client_direction_ignored", value=raw[:40])
    return None


# Keys a client may set *inside* ``stt_extra`` / ``tts_extra``. Tuning only.
#
# The adapters read the provider WebSocket host off these dicts (``stt_host``
# / ``tts_host``) and put the API key in that handshake, and Deepgram Nova /
# ElevenLabs forward any other key straight into the query string
# (``callback`` makes Deepgram POST transcripts wherever it says). A caller
# who can pick the host receives the key — on the composer sidecar that is the
# *platform's* key. So client extras are allow-listed to knobs the adapters
# consume as tuning, and merged *over* the server's extras rather than
# replacing them (a client sending ``{"speed": 1.1}`` must not wipe an org
# pin like ``dialect: emirati``). Server-side config (``runnable.voice_config``,
# env, org overrides) is unaffected and can still point at a self-hosted
# Munsit, on-prem Deepgram or a residency endpoint.
_OPENAI_STT_EXTRA = frozenset({"prompt", "threshold", "prefix_padding_ms", "silence_duration_ms", "noise_reduction"})
_OPENAI_TTS_EXTRA = frozenset({"instructions"})
# Gemini TTS takes the language and accent of a call as a tag (``language_code``: ``es-ES``, ``ca-ES``), and one
# free-text line for the accent of a director's brief (``accent``), the only way to an accent no tag names
# (Andalusian). A playground has to be able to set both.
_GEMINI_TTS_EXTRA = frozenset({"accent", "language_code"})
# Everything the Gemini adapter reads off ``tts_extra``. Only those two are client-settable; the rest is server
# config. None of it may reach another provider when a call switches away from Gemini.
_GEMINI_TTS_KEYS = _GEMINI_TTS_EXTRA | frozenset({"director_notes", "prefetch", "hold_ms"})
CLIENT_TUNING_STT_EXTRA = _OPENAI_STT_EXTRA | frozenset(
    {
        # Deepgram Flux / Nova
        "eot_timeout_ms",
        "eot_threshold",
        "eager_eot_threshold",
        "endpointing",
        "smart_format",
        "punctuate",
        "interim_results",
        # ElevenLabs Scribe + local VAD knobs (build_voice_session pops these for native-EOU providers)
        "commit_strategy",
        "audio_format",
        "min_speech_duration_ms",
        "vad_silence_threshold_secs",
        "vad_threshold",
        # Munsit
        "smart_turn",
        "channels",
    }
)
CLIENT_TUNING_TTS_EXTRA = (
    _OPENAI_TTS_EXTRA
    | _GEMINI_TTS_EXTRA
    | frozenset(
        {
            # ElevenLabs (``speed`` / ``stability`` below are shared with Munsit / Fish)
            "output_format",
            "audio_format",
            "auto_mode",
            "similarity_boost",
            "style",
            "use_speaker_boost",
            "inactivity_timeout",
            "tts_keepalive_interval",
            "apply_text_normalization",
            # Munsit / Fish
            "stability",
            "speed",
            "dialect",
            "latency",
            "volume",
            "condition_on_previous_chunks",
        }
    )
)

_CLIENT_TUNING_EXTRA = {"stt_extra": CLIENT_TUNING_STT_EXTRA, "tts_extra": CLIENT_TUNING_TTS_EXTRA}


def _merge_client_extra(field: str, server_extra: Any, client_extra: Any) -> dict[str, Any]:
    """Allow-listed client keys layered over the server's ``{stt,tts}_extra``."""
    base = dict(server_extra) if isinstance(server_extra, dict) else {}
    if not isinstance(client_extra, dict):
        logger.info("voice_client_config_ignored", field=field, reason="not an object", value=repr(client_extra)[:120])
        return base
    allowed = _CLIENT_TUNING_EXTRA[field]
    safe = {str(k): v for k, v in client_extra.items() if k in allowed and v is not None}
    dropped = sorted(str(k) for k in client_extra if k not in allowed)
    if dropped:
        # ``*_host`` / ``*_url`` / ``callback`` here is somebody probing for the
        # key, not a typo — worth a warning rather than the usual info line.
        hostile = [k for k in dropped if k.endswith(("_host", "_url")) or k == "callback"]
        log = logger.warning if hostile else logger.info
        log("voice_client_config_ignored", field=field, keys=dropped)
    return {**base, **safe}


def _coerce_client_number(updates: dict[str, Any], field: str) -> None:
    """Validate one numeric hello field in place. A bad value is dropped.

    ``model_copy`` later skips validation, and telephony parameters arrive as
    strings. One malformed knob keeps the operator's value instead of closing
    the socket. Booleans are rejected (``bool`` is an ``int`` subclass).
    """
    if field not in updates:
        return
    raw = updates[field]
    if isinstance(raw, bool):
        logger.info("voice_client_config_invalid", field=field)
        del updates[field]
        return
    try:
        updates[field] = getattr(VoiceConfig(**{field: raw}), field)
    except (ValidationError, TypeError, ValueError):
        logger.info("voice_client_config_invalid", field=field)
        del updates[field]


def _sanitize_entity_patience(updates: dict[str, Any]) -> None:
    """Drop a malformed hello value instead of failing the socket.

    ``model_copy`` does not re-validate. A non-bool or an out-of-range
    duration keeps the server's setting.
    """
    if "entity_patience" in updates and not isinstance(updates["entity_patience"], bool):
        logger.info("voice_client_entity_patience_invalid")
        del updates["entity_patience"]
    if "entity_patience_secs" not in updates:
        return
    try:
        if isinstance(updates["entity_patience_secs"], bool):
            raise TypeError("a boolean is not a duration")
        updates["entity_patience_secs"] = VoiceConfig(
            entity_patience_secs=updates["entity_patience_secs"]
        ).entity_patience_secs
    except (TypeError, ValueError):
        logger.info("voice_client_entity_patience_invalid")
        del updates["entity_patience_secs"]


def _drop_invalid_client_transcription(server: VoiceConfig, updates: dict[str, Any]) -> None:
    """Drop a hello that would send a hint the resolved transcriber rejects.

    ``model_copy`` does not re-run ``VoiceConfig`` validators. An untrusted
    ``language`` of ``ca`` on Flux multilingual used to replace a valid agent
    hint. A bad value is removed and the agent's language stays. A provider
    switch that would make the agent's language, ``stt_languages`` or keyterms illegal
    is removed too. This does not raise: the call still starts.

    The least is dropped, in this order: nothing; the hello's language; the
    hello's transcriber (``stt_provider`` and ``stt_model`` together), keeping
    its language for the agent's transcriber; both.
    """
    from ..voice.config import accepts_keyterms, flux_transcription_error
    from ..voice.language import normalize_language_tag

    if "language" in updates:
        raw = updates["language"]
        tag = normalize_language_tag(raw) if isinstance(raw, str) else None
        if tag is None:
            logger.info("voice_client_language_invalid", reason="not a language tag")
            del updates["language"]
        else:
            updates["language"] = tag

    if updates.get("pipeline", server.pipeline) == "live":
        # GPT-Live has no transcriber: ``language`` is only the prompt rule
        # ("Speak <Language> …"), so any well-formed tag stands. Checking it
        # against Flux's list dropped a hello of ``ca`` (or ``es-ES`` on a
        # model that wants ``es``) that the voice model speaks perfectly well.
        return

    if server.keyterms and ("stt_provider" in updates or "stt_model" in updates):
        # A provider-only switch can leave a foreign model id. Check the actual
        # adapter and model (e.g. Nova-3 for a switch from Flux to deepgram-nova).
        from ..voice.deepgram import effective_stt_model, resolve_stt, stt_provider_id

        model = str(updates.get("stt_model", server.stt_model) or "")
        try:
            stt = resolve_stt(str(updates.get("stt_provider", server.stt_provider) or ""), model=model)
            compatible = accepts_keyterms(stt_provider_id(stt), effective_stt_model(stt, model) or "")
        except ValueError:
            compatible = False
        if not compatible:
            logger.info("voice_client_stt_rejected", reason="incompatible keyterms")
            updates.pop("stt_provider", None)
            updates.pop("stt_model", None)

    def _error(*, keep_language: bool, keep_stt: bool) -> str | None:
        hello = updates if keep_stt else {}
        provider = str(hello.get("stt_provider", server.stt_provider) or "")
        model = str(hello.get("stt_model", server.stt_model) or "")
        language = updates["language"] if keep_language and "language" in updates else server.language
        return flux_transcription_error(
            provider=provider,
            model=model,
            language=language,
            stt_languages=server.stt_languages,
        )

    # The language goes before the transcriber. Once the transcriber goes, the
    # language is tried again: a tag the hello's Flux could not take may be one
    # the agent's own transcriber does.
    choices = ((True, True), (False, True), (True, False))
    keep_language, keep_stt = next(
        (choice for choice in choices if _error(keep_language=choice[0], keep_stt=choice[1]) is None),
        (False, False),
    )
    if not keep_language and "language" in updates:
        logger.info("voice_client_language_invalid", reason="unsupported for this transcriber")
        del updates["language"]
    if not keep_stt and ("stt_provider" in updates or "stt_model" in updates):
        logger.info("voice_client_stt_rejected", reason="language hints do not match the requested transcriber")
        updates.pop("stt_provider", None)
        updates.pop("stt_model", None)


def merge_client_voice_overrides(server_defaults: VoiceConfig, client: dict[str, Any]) -> VoiceConfig:
    """Apply the optional first WebSocket JSON message over the server config.

    Allowlist-filtered. Values are deliberately NOT re-validated here — client
    input gets per-key guards with fallbacks in :func:`build_voice_session`,
    so one bad value degrades that knob instead of closing the socket.
    ``filler`` and ``greeting`` are the exceptions: they're nested models, so
    they are deep-merged over the server default (a client tweaking
    ``delay_secs`` keeps the server's custom ``system_prompt``) and validated
    here — invalid → keep server's. ``stt_extra`` / ``tts_extra`` are likewise
    deep-merged, through :data:`CLIENT_TUNING_STT_EXTRA` /
    :data:`CLIENT_TUNING_TTS_EXTRA` — a caller never picks the provider host.
    """
    updates = omit_empty_voice_blocks(
        {k: v for k, v in client.items() if k in CLIENT_SETTABLE_VOICE_FIELDS and v is not None}
    )
    # Resolve the playground's pickers before the usual language validation.
    # A fallback re-merges the original hello as cascaded, without the live
    # reply pin (or "follow"). Direct clients can still use the unscoped keys.
    if updates.get("pipeline", server_defaults.pipeline) == "live":
        picker, language_field = "live_language", "reply_language"
    else:
        picker, language_field = "cascaded_language", "language"
    if language_field in CLIENT_SETTABLE_VOICE_FIELDS and client.get(picker) is not None:
        updates[language_field] = client[picker]
    if "live_instructions" in updates and not isinstance(updates["live_instructions"], str):
        logger.info("voice_client_live_instructions_invalid")
        del updates["live_instructions"]
    if "tool_beat_secs" in updates:
        # model_copy below deliberately skips validation. Telephony parameters
        # arrive as strings; accept numeric strings but retain the operator's
        # value when this individual knob is malformed.
        try:
            if isinstance(updates["tool_beat_secs"], bool):
                raise TypeError("a boolean is not a pause duration")
            updates["tool_beat_secs"] = VoiceConfig(tool_beat_secs=updates["tool_beat_secs"]).tool_beat_secs
        except (ValueError, TypeError):
            logger.info("voice_client_tool_beat_invalid")
            del updates["tool_beat_secs"]
    for field in ("max_tts_pause_secs", "tts_quiet_dbfs", "tts_tempo"):
        _coerce_client_number(updates, field)
    if "hangup_grace_secs" in updates:
        # Same as tool_beat_secs: telephony parameters arrive as strings, and
        # model_copy below skips validation. A bad value keeps the server's.
        try:
            if isinstance(updates["hangup_grace_secs"], bool):
                raise TypeError("a boolean is not a grace duration")
            updates["hangup_grace_secs"] = VoiceConfig(hangup_grace_secs=updates["hangup_grace_secs"]).hangup_grace_secs
        except (ValueError, TypeError):
            logger.info("voice_client_hangup_grace_invalid")
            del updates["hangup_grace_secs"]
    if "reply_language" in updates:
        # model_copy skips the field validator. A hello of "english" would
        # otherwise reach VoiceSession and raise before the call starts.
        # Blank is unset and must not wipe a server pin. Null never arrives
        # here (None is omitted above).
        from ..voice.language import parse_reply_language

        raw_reply = updates["reply_language"]
        try:
            parsed_reply = parse_reply_language(raw_reply)
        except (TypeError, ValueError):
            logger.info("voice_client_reply_language_invalid")
            del updates["reply_language"]
        else:
            if parsed_reply is None:
                del updates["reply_language"]
            else:
                updates["reply_language"] = parsed_reply
    if "voice" in updates:
        voice = updates["voice"]
        if isinstance(voice, str) and voice.strip():
            updates["voice"] = voice.strip()
        else:
            # Studio's unselected picker may send "". A blank/malformed
            # override must not erase a working Agent/operator voice.
            updates.pop("voice")
    ignored = sorted(
        k
        for k, v in client.items()
        if v is not None and k not in CLIENT_SETTABLE_VOICE_FIELDS and k not in _HELLO_ONLY_KEYS
    )
    if ignored:
        logger.info("voice_client_config_ignored", keys=ignored)
    _sanitize_entity_patience(updates)
    for field in ("stt_extra", "tts_extra"):
        if field in updates:
            updates[field] = _merge_client_extra(field, getattr(server_defaults, field), updates[field])
    if "filler" in updates:
        base = server_defaults.filler
        patch = updates["filler"]
        if isinstance(patch, FillerConfig):
            patch = patch.model_dump(include=patch.model_fields_set)
        if not isinstance(patch, dict):
            logger.info("voice_client_filler_invalid")
            del updates["filler"]
        else:
            merged_filler = {
                **(base.model_dump(include=base.model_fields_set) if base is not None else {}),
                **patch,
            }
            try:
                updates["filler"] = FillerConfig.model_validate(merged_filler)
            except ValidationError:
                logger.info("voice_client_filler_invalid")
                del updates["filler"]
    if "greeting" in updates:
        _merge_client_greeting(server_defaults, updates, "greeting")
    if "outbound_greeting" in updates:
        _merge_client_greeting(server_defaults, updates, "outbound_greeting")
    if "user_idle" in updates:
        _merge_client_user_idle(server_defaults, updates)
    _drop_invalid_client_transcription(server_defaults, updates)
    # ``model_copy`` marks every update key as set, so a client ``""`` on
    # ``outbound_greeting`` reads as "declared: silence" in
    # :func:`greeting_for_direction`, exactly like the agent's own ``""``.
    return server_defaults.model_copy(update=updates)


def _merge_client_greeting(server_defaults: VoiceConfig, updates: dict[str, Any], field: str) -> None:
    """Resolve the client's ``greeting`` / ``outbound_greeting`` override in place.

    ``model_copy`` below runs no validators, so the coercion the ``VoiceConfig``
    field does for a bare string has to happen here too — and a bare string is
    the only spelling the telephony ``<Parameter>`` channel can send. It is
    treated as a *text* override so the server keeps owning policy
    (``interruptible``, ``delay_ms``); ``""`` switches the opener off for this
    call, which is the one way a client can subtract a nested default.

    An ``outbound_greeting`` patch merges over the opener outbound would
    otherwise use — the agent's ``outbound_greeting`` when declared, else its
    ``greeting`` — so a client tweaking one field keeps the rest of it.
    """
    base = getattr(server_defaults, field)
    if field == "outbound_greeting" and "outbound_greeting" not in server_defaults.model_fields_set:
        base = server_defaults.greeting
    base_data = base.model_dump(include=base.model_fields_set) if base is not None else {}
    raw = updates[field]
    if isinstance(raw, str):
        if not raw.strip():
            updates[field] = None
            return
        patch: Any = {"text": raw}
    elif isinstance(raw, GreetingConfig):
        patch = raw.model_dump(include=raw.model_fields_set)
    else:
        patch = raw
    if not isinstance(patch, dict):
        logger.info("voice_client_greeting_invalid", field=field, value=repr(raw))
        del updates[field]
        return
    try:
        updates[field] = GreetingConfig.model_validate({**base_data, **patch})
    except ValidationError:
        logger.info("voice_client_greeting_invalid", field=field, value=repr(raw))
        del updates[field]


def _merge_client_user_idle(server_defaults: VoiceConfig, updates: dict[str, Any]) -> None:
    """Resolve the client's ``user_idle`` override in place.

    Same contract as the greeting: a dict deep-merges over the server's block
    and is validated (invalid → keep the server's); ``""`` switches the idle
    watcher off for this call — ``UserIdleConfig`` has no ``enabled`` flag and
    ``None`` cannot cross the override merge.
    """
    base = server_defaults.user_idle
    base_data = base.model_dump(include=base.model_fields_set) if base is not None else {}
    raw = updates["user_idle"]
    if isinstance(raw, str) and not raw.strip():
        updates["user_idle"] = None
        return
    if isinstance(raw, UserIdleConfig):
        raw = raw.model_dump(include=raw.model_fields_set)
    if not isinstance(raw, dict):
        logger.info("voice_client_user_idle_invalid", value=repr(raw))
        del updates["user_idle"]
        return
    try:
        updates["user_idle"] = UserIdleConfig.model_validate({**base_data, **raw})
    except ValidationError:
        logger.info("voice_client_user_idle_invalid", value=repr(raw))
        del updates["user_idle"]


def runnable_meta_for_voice_page(runnable: Any, import_spec: str) -> dict[str, Any]:
    """Serializable identity for the voice UI (same object as ``/run``)."""
    name = str(getattr(runnable, "name", "") or "").strip()
    kind = ""
    md = getattr(runnable, "metadata", None)
    if isinstance(md, dict) and md.get("type"):
        kind = str(md["type"])
    if not kind:
        kind = type(runnable).__name__
    model = getattr(runnable, "model", None)
    model_s = str(model).strip() if isinstance(model, str) else ""
    return {
        "name": name,
        "kind": kind,
        "import_spec": (import_spec or "").strip(),
        "model": model_s,
        # What the agent's own ``voice_config`` declares (same wire form as
        # ``GET /voice_config``): the page shows these as the "server default"
        # behind each knob instead of an opaque label.
        "voice_config": declared_voice_config(runnable),
        # Lets the page enable its call-context field instead of offering a
        # control the server would silently drop.
        "allow_client_call_context": client_call_context_allowed(),
    }


_VOICE_HTML_META_TOKEN = "__TIMBAL_VOICE_RUNNABLE_META_JSON__"


_TRUTHY = frozenset({"1", "true", "t", "yes", "y", "on"})
_FALSY = frozenset({"0", "false", "f", "no", "n", "off"})


def client_call_context_allowed() -> bool:
    """Whether a browser may seed ``call_context`` over the hello.

    Off by default, and it must stay that way anywhere real: call context is
    caller *identity* (``rep_id``, ``from``) that a callable ``system_prompt``
    trusts, and on telephony it is established by the webhook — not by whoever
    is on the far end. ``TIMBAL_VOICE_ALLOW_CLIENT_CALL_CONTEXT=1`` opens it so
    the playground can exercise an identity-driven prompt without placing a
    real call.
    """
    return os.environ.get("TIMBAL_VOICE_ALLOW_CLIENT_CALL_CONTEXT", "").strip().lower() in _TRUTHY


def client_call_context(config: dict[str, Any]) -> dict[str, str]:
    """Read the hello's ``call_context``, or ``{}`` when the door is shut."""
    raw = config.get("call_context")
    if not isinstance(raw, dict) or not raw:
        return {}
    if not client_call_context_allowed():
        logger.info("voice_client_call_context_ignored", keys=sorted(map(str, raw)))
        return {}
    out = {str(k): str(v) for k, v in raw.items() if isinstance(v, str | int | float) and str(v)}
    if out:
        logger.warning(
            "voice_client_call_context_accepted",
            keys=sorted(out),
            hint="TIMBAL_VOICE_ALLOW_CLIENT_CALL_CONTEXT is a development switch — the caller is setting their own identity",
        )
    return out


def client_parent_run_id(config: dict[str, Any]) -> str | None:
    """Read the hello's ``parent_id``, or ``None`` when the door is shut.

    A parent run id is not a voice knob — it says which conversation this
    caller is joining, and a browser that can set it can attach itself to
    somebody else's thread and read its memory. In production it must ride the
    server-minted dial; the hello path exists for the playground and sits
    behind the same gate as ``call_context``, deliberately — both are the
    caller asserting its own identity, and one policy switch is enough.
    """
    raw = config.get("parent_id")
    if not isinstance(raw, str) or not raw.strip():
        return None
    if not client_call_context_allowed():
        logger.info("voice_client_parent_id_ignored")
        return None
    logger.warning(
        "voice_client_parent_id_accepted",
        parent_id=raw.strip(),
        hint="TIMBAL_VOICE_ALLOW_CLIENT_CALL_CONTEXT is a development switch — the caller is choosing the thread it joins",
    )
    return raw.strip()


def voice_media_owned_by_platform() -> bool:
    """Sidecar owns STT/TTS/VAD; this process is headless ``/stream`` only."""
    return os.environ.get("TIMBAL_VOICE_MEDIA_OWNER", "").strip().lower() == "platform"


def voice_warmup_intended(runnable: Any) -> bool:
    """Whether server boot should pre-import the voice stack and pre-load ONNX models.

    Historically this ran for every Agent app whenever the ``timbal[voice]``
    extra was installed, which meant non-voice deployments (e.g. platform
    images built from ``timbal[all]``) downloaded and loaded Smart Turn +
    Namo + Silero at boot for nothing.

    Policy, in order:

    1. ``TIMBAL_VOICE_MEDIA_OWNER=platform``: never. Media is the sidecar;
       loading onnxruntime here is the dest-box SIGSEGV inside bwrap.
       Beats ``TIMBAL_VOICE_WARMUP=1`` — a leftover playground/ProjectVar
       must not turn a headless box back into a media process.
    2. ``TIMBAL_VOICE_WARMUP`` env: truthy forces warmup (the playground
       launcher sets this for its child servers), falsy disables it.
    3. The runnable declares ``voice_config`` — clearly a voice app.
    4. Any *other* ``TIMBAL_VOICE_*`` / ``ELEVENLABS_VOICE_ID`` env is set —
       the deployment is voice-configured even if the runnable isn't.
       ``TIMBAL_VOICE_WARMUP`` and ``TIMBAL_VOICE_MEDIA_OWNER`` themselves
       are not media-intent (they are this function's inputs).
    5. Otherwise: no warmup.
    """
    if voice_media_owned_by_platform():
        return False
    override = os.environ.get("TIMBAL_VOICE_WARMUP", "").strip().lower()
    if override in _TRUTHY:
        return True
    if override in _FALSY:
        return False
    if getattr(runnable, "voice_config", None) is not None:
        return True
    if os.environ.get("ELEVENLABS_VOICE_ID"):
        return True
    return any(
        k.startswith("TIMBAL_VOICE_") and k not in ("TIMBAL_VOICE_WARMUP", "TIMBAL_VOICE_MEDIA_OWNER")
        for k in os.environ
    )


def _resolve_configured_stt(provider: str, model: str | None) -> Any:
    """``resolve_stt``, refusing Deepgram without ``DEEPGRAM_API_KEY`` (``ValueError``).

    Deepgram reads its key only at connect. Flux is the default, so a deployment
    with only ElevenLabs credentials would fail every session there instead of
    falling back to Scribe. Callers check per session rather than once at boot:
    restored serverless boxes receive their env after the server starts.
    """
    from ..voice.deepgram import resolve_stt, stt_provider_id

    stt = resolve_stt(provider, model=model)
    if stt_provider_id(stt).startswith("deepgram") and not os.environ.get("DEEPGRAM_API_KEY"):
        raise ValueError("DEEPGRAM_API_KEY is not set")
    return stt


def voice_onnx_warmup_intended(voice_config: VoiceConfig) -> bool:
    """Whether boot should pre-load Smart Turn / Namo / Silero.

    Same detector choice the session will make
    (:func:`select_turn_detector_spec`). Native-EOU STT (Flux, Munsit) forces
    the provider turn detector, so those ONNX models never run — loading them
    anyway races the first turn with HuggingFace downloads on a cold box.

    Can be *heavy*: with ``turn_detector=None`` the spec resolution builds the
    default detector, importing onnxruntime/transformers. Call it off the
    event loop (``warmup_voice_stack`` runs it in the import executor).
    """
    from ..voice.turn_detection import LocalAudioTurnDetector

    try:
        stt = _resolve_configured_stt(voice_config.stt_provider, voice_config.stt_model)
    except ValueError:
        stt = None
    spec = select_turn_detector_spec(
        voice_config.turn_detector,
        None,
        stt_native_eou=bool(getattr(stt, "native_eou", False)),
    )
    if isinstance(spec, LocalAudioTurnDetector):
        return True
    if isinstance(spec, str) and spec.strip().lower() in (
        "local",
        "audio",
        "smart_turn",
        "local_streaming",
        "streaming",
    ):
        return True
    return False


async def warmup_voice_stack(voice_config: VoiceConfig, *, livekit: bool | None = None) -> None:
    """Background warmup at server boot so the first voice session starts fast.

    Three tiers, all best-effort:

    * **Imports** (always): voice adapters (ElevenLabs + Deepgram). The
      ``timbal[voice]`` extra (numpy/onnxruntime + Smart Turn/Namo/Silero)
      is imported only when those ONNX models will actually run.
    * **LiveKit FFI**: ``livekit.rtc`` loads a native library on first import,
      which otherwise lands inside the first dial's join budget (see
      ``_JOIN_TIMEOUT_SECS`` in :mod:`timbal.server.livekit_session`).
      ``livekit=None`` auto-detects from the env: ``TIMBAL_VOICE_TRANSPORT``
      (serverless boot-env dials) or ``TIMBAL_LIVEKIT_URL`` (long-lived
      servers pin the dialable URL — the composer sidecar gets it from the
      monolith supervisor). Pass a bool to override either way.
    * **Models**: load Smart Turn + Namo + Silero when the session's turn
      detector is local. Skipped for Flux / ``provider`` EOU — see
      :func:`voice_onnx_warmup_intended`.
    """
    if livekit is None:
        livekit = os.environ.get("TIMBAL_VOICE_TRANSPORT", "").strip().lower() == "livekit" or bool(
            os.environ.get("TIMBAL_LIVEKIT_URL", "").strip()
        )
    loop = asyncio.get_running_loop()

    def _import_stack() -> bool:
        import importlib

        live = voice_config.pipeline == "live"
        if live:
            # GPT-Live owns ears, mouth and turn-taking: the session needs the
            # transport and its socket library, not the STT / TTS adapters.
            importlib.import_module("timbal.voice.openai_live")
            with contextlib.suppress(ImportError):
                importlib.import_module("websockets.asyncio.client")
        else:
            importlib.import_module("timbal.voice.elevenlabs")
            importlib.import_module("timbal.voice.deepgram")
        if livekit:
            try:
                importlib.import_module("livekit.rtc")
            except Exception:  # noqa: BLE001
                # ImportError: timbal[voice-livekit] not installed — the dial
                # will 501. Anything else (OSError from a broken native lib):
                # equally best-effort, and it must not knock out the ONNX
                # model-warmup tier below.
                pass
        # The detector-choice probe can itself import onnxruntime/transformers
        # (default turn_detector resolution) — must stay in this executor, off
        # the event loop and under the caller's except.
        if live or not voice_onnx_warmup_intended(voice_config):
            return False
        try:
            importlib.import_module("timbal.voice.smart_turn")
            importlib.import_module("timbal.voice.namo")
            importlib.import_module("timbal.voice.vad")
        except ImportError:
            pass  # timbal[voice] extra not installed — heuristics only
        return True

    try:
        load_onnx = await loop.run_in_executor(None, _import_stack)
    except Exception as e:
        logger.debug("voice_warmup_import_failed", error=str(e))
        return

    if not load_onnx:
        logger.info(
            "voice_warmup_skip_onnx", reason="live_pipeline" if voice_config.pipeline == "live" else "provider_eou"
        )
        return

    try:
        from ..voice.turn_detection import LocalAudioTurnDetector, resolve_turn_detector
        from ..voice.vad import SileroVad

        td = voice_config.turn_detector
        detector = None
        if isinstance(td, LocalAudioTurnDetector):
            detector = td
        elif isinstance(td, str) and td.strip().lower() in (
            "local",
            "audio",
            "smart_turn",
            "local_streaming",
            "streaming",
        ):
            detector = resolve_turn_detector(td)
        elif td is None:
            # "local" is the default for non-Flux STT (see the session setup), and
            # the playground also switches to Smart Turn on first Start.
            detector = resolve_turn_detector("local")

        if isinstance(detector, LocalAudioTurnDetector):
            from ..voice.providers import AudioInputConfig

            await detector.start(AudioInputConfig(sample_rate=16_000))
            await SileroVad().start(sample_rate=16_000)
            logger.info("voice_models_warmed")
    except Exception as e:
        logger.debug("voice_warmup_models_failed", error=str(e))


@router.get("/")
async def voice_page(request: Request) -> HTMLResponse:
    runnable = getattr(request.app.state, "runnable", None)
    import_spec = os.environ.get("TIMBAL_RUNNABLE", "")
    meta = (
        runnable_meta_for_voice_page(runnable, import_spec)
        if runnable is not None
        else {"name": "", "kind": "", "import_spec": import_spec}
    )
    meta["version"] = timbal_version
    html = _HTML_PATH.read_text(encoding="utf-8")
    if _VOICE_HTML_META_TOKEN not in html:
        msg = f"voice.html is missing the {_VOICE_HTML_META_TOKEN!r} placeholder"
        raise RuntimeError(msg)
    body = json.dumps(meta)
    html = html.replace(_VOICE_HTML_META_TOKEN, body)
    return HTMLResponse(html)


@router.get("/meta")
async def voice_meta(request: Request) -> dict[str, Any]:
    """Runnable identity + model catalog as JSON.

    Same payload as the blob injected into the served HTML — this endpoint
    exists for the *standalone* playground (opened from the launcher or the
    filesystem), which can't get the injection and fetches it cross-origin
    from whatever local server it's pointed at.
    """
    runnable = getattr(request.app.state, "runnable", None)
    import_spec = os.environ.get("TIMBAL_RUNNABLE", "")
    meta = (
        runnable_meta_for_voice_page(runnable, import_spec)
        if runnable is not None
        else {"name": "", "kind": "", "import_spec": import_spec}
    )
    meta["version"] = timbal_version
    return meta


@router.get("/ambience")
async def ambience_index() -> dict[str, Any]:
    """Preset catalog for the playground picker."""
    return {"presets": sorted(AMBIENT_PRESETS)}


@router.get("/ambience/current")
async def ambience_current(request: Request) -> FileResponse:
    """The track configured on this server (preset or custom file).

    This is the only way a custom server-side file reaches the browser —
    clients never send paths.
    """
    cfg = getattr(request.app.state, "voice_config", None)
    ambient = cfg.ambient if cfg is not None else None
    if ambient is None:
        raise HTTPException(status_code=404, detail="No ambient audio configured")
    return FileResponse(await _ambient_path(ambient.source))


@router.get("/ambience/{name}")
async def ambience_preset(name: str) -> FileResponse:
    """Known presets only — never an arbitrary path."""
    name = name.strip().lower()
    if name not in AMBIENT_PRESETS:
        raise HTTPException(status_code=404, detail=f"Unknown ambience preset {name!r}")
    return FileResponse(await _ambient_path(name))


async def _ambient_path(source: str) -> Path:
    """Presets download lazily from the CDN into ``~/.cache/timbal/ambience``."""
    try:
        return await asyncio.to_thread(ensure_ambient_source, source)
    except Exception as e:
        logger.warning("ambience_fetch_failed", source=source, error=str(e))
        raise HTTPException(status_code=502, detail=f"Ambience source unavailable: {e}") from e


def select_turn_detector_spec(server_spec: Any, client_spec: Any, *, stt_native_eou: bool) -> Any:
    """Choose the turn detector for a session: a mode name, instance, or factory.

    ``server_spec`` comes from ``runnable.voice_config`` and may be any of those
    three. ``client_spec`` comes over the wire and is honoured only as a mode
    name — a browser must not be able to inject a callable — but is otherwise
    preferred, so the playground can A/B detectors.

    The choice is made here rather than in
    :func:`~timbal.voice.turn_detection.resolve_turn_detector` because it turns
    on the STT: whichever mode is best depends on how well the provider
    endpoints, and only the session setup knows which provider is in play.

    ``stt_native_eou`` is the provider's
    :attr:`~timbal.voice.providers.SpeechToText.native_eou` capability —
    Deepgram Flux and Munsit today.
    """
    spec = server_spec
    if isinstance(client_spec, str) and client_spec.strip():
        spec = client_spec
    elif client_spec is not None and not isinstance(client_spec, str):
        logger.warning("voice_ws_bad_turn_detector", error="client turn_detector must be a mode name string")

    mode = spec.strip().lower() if isinstance(spec, str) else None
    if stt_native_eou:
        # The provider owns EOU (Flux TurnInfo ~260ms; Munsit endpointing +
        # smart_turn). Local/lexical run *after* the provider's turn end and
        # add a second HOLD tax; they also disable the useful Provider path.
        # Force provider unless the caller explicitly picked heuristic/raw/
        # provider.
        if mode is None or mode in ("local", "audio", "smart_turn", "local_streaming", "streaming", "lexical"):
            if spec is not None:
                # Includes an instance or factory from voice_config, which this
                # overrides too — worth saying so rather than silently ignoring.
                logger.info("voice_ws_native_eou_overrides_turn_detector", requested=str(spec), using="provider")
            return "provider"
        return spec
    if spec is not None:
        return spec

    # Nothing chosen — same rule as ``resolve_turn_detector(None)``: local when
    # the voice extra is present, lexical otherwise. Never the holdless heuristic.
    from ..voice.turn_detection import resolve_turn_detector

    resolved = resolve_turn_detector(None)
    mode = "local" if getattr(resolved, "audio_eou", None) is not None else "lexical"
    logger.info("voice_ws_default_turn_detector", using=mode)
    return mode


def build_voice_session(
    runnable: Any,
    defaults: VoiceConfig,
    client_config: dict[str, Any],
    *,
    playback_tracker: Any = None,
    paced: bool = False,
    call_context: dict[str, Any] | None = None,
    parent_run_id: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Resolve voice config into a ``VoiceSession`` plus ``session_started`` metadata.

    Transport-agnostic: the WebSocket handler and the WebRTC route both call
    this with their own client config dict. ``playback_tracker`` lets a paced
    transport substitute its own position source for the default
    client-acked estimate. Use ``paced=True`` when the tracker needs the
    resolved session rate and will be attached before playback starts.
    ``call_context`` is per-call identity (``rep_id``,
    ``from``, …) that a callable ``system_prompt`` reads off the session bag —
    deliberately separate from ``client_config``, which is voice knobs only.
    ``parent_run_id`` is the run this call continues (text → voice): session
    identity like ``call_context``, minted by whoever authorized the call.

    Returns ``(session, meta)`` where ``meta`` holds the resolved identity
    keys (``stt_provider``, ``stt_model``, ``model``, ``turn_detector``) that
    transports include in their ``session_started`` payload.
    """
    from ..voice import VoiceSession
    from ..voice.deepgram import (
        effective_stt_model,
        resolve_stt,
        stt_provider_id,
    )
    from ..voice.providers import AudioInputConfig, AudioOutputConfig, is_gemini_tts_provider, resolve_tts
    from ..voice.turn_detection import ProviderTurnDetector, resolve_turn_detector

    merged = merge_client_voice_overrides(defaults, client_config)

    if merged.pipeline == "live":
        try:
            return _build_live_session(
                runnable,
                defaults,
                merged,
                client_config,
                call_context=call_context,
                parent_run_id=parent_run_id,
                paced=paced or playback_tracker is not None,
            )
        except ValueError as e:
            # Unsupported audio format for GPT-Live (PCM is 16/24 kHz only): fall
            # back to the cascaded pipeline rather than a socket that never speaks.
            logger.warning("voice_live_unavailable", error=str(e), hint="falling back to cascaded pipeline")
            # Merge again as cascaded: the live merge skipped the transcriber
            # checks on ``language``, which this pipeline needs.
            merged = merge_client_voice_overrides(
                defaults.model_copy(update={"pipeline": "cascaded"}),
                {k: v for k, v in client_config.items() if k != "pipeline"},
            )

    stt_provider = merged.stt_provider
    stt_model_requested = merged.stt_model
    try:
        stt = _resolve_configured_stt(stt_provider, stt_model_requested)
    except ValueError as e:
        logger.warning(
            "voice_ws_bad_stt_provider",
            error=str(e),
            requested_provider=stt_provider,
            requested_model=stt_model_requested,
        )
        # Fallback must not keep a Flux/Nova/Munsit model id on the ElevenLabs
        # wire, or the client/config log will claim another provider while
        # Scribe runs.
        stt = resolve_stt("elevenlabs")
        stt_model_requested = None
    stt_native_eou = bool(getattr(stt, "native_eou", False))
    # Config id for clients/logs (``deepgram-flux``), not the class name.
    stt_provider = stt_provider_id(stt)
    stt_model = effective_stt_model(stt, stt_model_requested)

    tts_model_requested = merged.tts_model
    tts_voice_requested = merged.voice
    try:
        tts = resolve_tts(merged.tts_provider)
    except ValueError as e:
        logger.warning("voice_ws_bad_tts_provider", error=str(e), requested_provider=merged.tts_provider)
        # Same rule as the STT fallback: a Munsit/Fish model id or voice must
        # not survive onto the ElevenLabs wire, or the socket fails on a config
        # the session reports as ElevenLabs. The voice is a required *path*
        # segment there, so substitute the default rather than clearing it.
        tts = resolve_tts("elevenlabs")
        tts_model_requested = None
        tts_voice_requested = DEFAULT_VOICE_ID
    # Config id for clients/logs (``fishaudio``), not the class name.
    tts_provider = tts.provider_id
    if tts_provider == "elevenlabs":
        voice = tts_voice_requested.strip() if isinstance(tts_voice_requested, str) else ""
        if not voice:
            # model_copy / platform session knobs bypass VoiceConfig validation.
            # Keep this final guard provider-specific: other TTS adapters own
            # their defaults and must not receive an ElevenLabs voice id here.
            configured = defaults.voice.strip() if isinstance(defaults.voice, str) else ""
            voice = configured or DEFAULT_VOICE_ID
            logger.info("voice_tts_default_selected", provider=tts_provider, reason="missing_voice")
        tts_voice_requested = voice

    # The merge allow-lists client extras over the server's (never the host);
    # ``model_copy`` ran no validators, so still tolerate a non-dict rather
    # than 500-ing the socket.
    stt_extra = dict(merged.stt_extra) if isinstance(merged.stt_extra, dict) else {}
    tts_extra = dict(merged.tts_extra) if isinstance(merged.tts_extra, dict) else {}
    # Switching providers must not forward new OpenAI client options to the
    # older adapters. Preserve their existing server-side passthrough config.
    if stt_provider != "openai":
        for key in _OPENAI_STT_EXTRA:
            stt_extra.pop(key, None)
            if defaults.stt_provider != "openai" and isinstance(defaults.stt_extra, dict) and key in defaults.stt_extra:
                stt_extra[key] = defaults.stt_extra[key]
    if tts_provider != "openai":
        for key in _OPENAI_TTS_EXTRA:
            tts_extra.pop(key, None)
            if defaults.tts_provider != "openai" and isinstance(defaults.tts_extra, dict) and key in defaults.tts_extra:
                tts_extra[key] = defaults.tts_extra[key]
    if tts_provider != "gemini":
        # ElevenLabs and Deepgram forward unknown keys into their query string: what a call set for Gemini
        # (``language_code``, ``accent``) and a Gemini agent's ``director_notes``, ``prefetch`` and ``hold_ms``
        # must not reach them. An agent of theirs keeps the ``language_code`` it set for its own provider.
        gemini_defaults = is_gemini_tts_provider(defaults.tts_provider)
        for key in _GEMINI_TTS_KEYS:
            tts_extra.pop(key, None)
            if not gemini_defaults and isinstance(defaults.tts_extra, dict) and key in defaults.tts_extra:
                tts_extra[key] = defaults.tts_extra[key]
    if stt_native_eou:
        # Scribe-tuned VAD knobs don't apply to a provider-side turn machine
        # (Flux, Munsit).
        for k in ("commit_strategy", "min_speech_duration_ms", "vad_silence_threshold_secs", "vad_threshold"):
            stt_extra.pop(k, None)
    # One helper, one query value. During-speech prediction and speculative
    # generation both need EagerEndOfTurn. Whichever is on (or both) sets
    # eager_eot_threshold once, strictly below eot_threshold.
    eager_eot_threshold: float | None = None
    wants_flux_eager = (merged.predict_during_speech is True and stt_native_eou) or (
        merged.speculative_generation.enabled and stt_provider == "deepgram-flux"
    )
    if wants_flux_eager:
        from ..voice.deepgram import DeepgramFluxSTT

        if isinstance(stt, DeepgramFluxSTT):
            # Flux emits EagerEndOfTurn only when this query param is set.
            # Local VAD force-commit stays off: Flux commit() is a no-op.
            from ..voice.predictive_eou import flux_eager_threshold

            eager_eot_threshold = flux_eager_threshold(stt_extra)
            stt_extra["eager_eot_threshold"] = str(eager_eot_threshold)
    # Copy the agent's phrases. Later set_keyterms edits this session only.
    audio_in = AudioInputConfig(
        model=stt_model,
        language=merged.language,
        languages=list(merged.stt_languages or []),
        keyterms=list(merged.keyterms or []),
        sample_rate=merged.sample_rate,
        encoding=merged.encoding,
        extra=stt_extra,
    )
    audio_out = AudioOutputConfig(
        model=tts_model_requested,
        voice=tts_voice_requested,
        sample_rate=merged.sample_rate,
        encoding=merged.encoding,
        extra=tts_extra,
    )

    # ``runnable.voice_config`` may supply a TurnDetector instance, factory, or
    # a mode name ("heuristic"|"provider"|"local"|"lexical"). The client JSON
    # may additionally select a *mode name* (string only — useful for A/B
    # testing detectors from the playground); instances and factories can never
    # come over the wire. When neither picks one, the server chooses by STT
    # (native EOU → provider; else the resolver default — local / lexical).
    turn_detector = None
    raw_td = select_turn_detector_spec(
        defaults.turn_detector,
        client_config.get("turn_detector"),
        stt_native_eou=stt_native_eou,
    )
    try:
        # voice_config is process-wide; VoiceSession clones the resolved
        # detector so concurrent connections never share buffers/lifecycle.
        # ``None`` / bad specs fall through to the resolver default (local).
        turn_detector = resolve_turn_detector(raw_td)
    except (TypeError, ValueError) as e:
        logger.warning("voice_ws_bad_turn_detector", error=str(e))
        turn_detector = resolve_turn_detector(None)
    turn_detector_label = type(turn_detector).__name__

    # Optional bool: force the local VAD endpointing fast path on/off. Default
    # (absent / non-bool) is auto — on when the detector has an audio EOU model
    # and timbal[voice] is installed. Client hello may override the server value.
    vad_endpointing = merged.vad_endpointing
    if not isinstance(vad_endpointing, bool):
        vad_endpointing = None
    if stt_native_eou:
        # Flux/Munsit have no force-commit (commit() is a no-op). During-speech
        # prediction on Flux uses EagerEndOfTurn instead of this fast path.
        vad_endpointing = False

    # Playground / client may override the Agent's LLM for this session only.
    raw_model = merged.model
    model_override = raw_model.strip() if isinstance(raw_model, str) and "/" in raw_model.strip() else None
    llm_model = model_override or (str(runnable.model) if isinstance(getattr(runnable, "model", None), str) else None)
    # The opener depends on who placed the call, which only the host knows
    # (``direction`` on the hello / dial config). Unsaid → inbound rules.
    direction = client_call_direction(client_config)
    greeting = greeting_for_direction(merged, outbound=direction == "outbound")
    logger.info(
        "voice_session_config",
        stt=type(stt).__name__,
        stt_provider=stt_provider,
        stt_model=stt_model,
        stt_model_requested=merged.stt_model,
        tts=type(tts).__name__,
        tts_provider=tts_provider,
        model=llm_model,
        turn_detector=turn_detector_label,
        vad_endpointing="auto" if vad_endpointing is None else vad_endpointing,
        min_delay_secs=merged.min_delay_secs,
        stop_silence_secs=merged.stop_silence_secs,
        first_flush_min_words=merged.first_flush_min_words,
        predict_during_speech=merged.predict_during_speech is True,
        entity_patience=merged.entity_patience,
        direction=direction,
        greeting=(None if greeting is None else ((greeting.text or "")[:80] or "<generated>")),
        user_idle=merged.user_idle is not None,
        hangup_grace_secs=merged.hangup_grace_secs,
        dtmf_timeout_secs=merged.dtmf_timeout_secs,
        hesitation_rate=merged.hesitation.rate if merged.hesitation is not None else None,
    )

    session_kwargs: dict[str, Any] = {}
    if merged.filler is not None and merged.filler.enabled:
        session_kwargs["filler"] = merged.filler
    # Server-side only: not in the hello allowlist, so this is the agent's.
    if merged.hesitation is not None and merged.hesitation.enabled:
        session_kwargs["hesitation"] = merged.hesitation
    # Server-side only, like hesitation: how the agent's own words are said.
    if merged.audio_tags is not None and merged.audio_tags.enabled:
        session_kwargs["audio_tags"] = merged.audio_tags
    if merged.adaptive_tempo is not None and merged.adaptive_tempo.enabled:
        session_kwargs["adaptive_tempo"] = merged.adaptive_tempo
    if merged.backchannel is not None and merged.backchannel.enabled:
        session_kwargs["backchannel"] = merged.backchannel
    if merged.digit_readback_lengths:
        session_kwargs["digit_readback_lengths"] = merged.digit_readback_lengths
    if merged.pronunciations:
        session_kwargs["pronunciations"] = merged.pronunciations
    if greeting is not None:
        session_kwargs["greeting"] = greeting
    if merged.user_idle is not None:
        session_kwargs["user_idle"] = merged.user_idle
    if merged.ignore_backchannels:
        session_kwargs["ignore_backchannels"] = True
    if merged.hold_unfinished_secs is not None:
        if isinstance(turn_detector, ProviderTurnDetector):
            session_kwargs["hold_unfinished_secs"] = merged.hold_unfinished_secs
        else:
            logger.info(
                "voice_hold_unfinished_ignored",
                reason="turn_detector_not_provider",
                turn_detector=turn_detector_label,
            )
    if merged.predict_during_speech is True:
        session_kwargs["predict_during_speech"] = True
        if eager_eot_threshold is not None:
            session_kwargs["eager_eot_threshold"] = eager_eot_threshold
    if merged.tool_beat_secs is not None:
        session_kwargs["tool_beat_secs"] = merged.tool_beat_secs
    # Always the agent's floors. A caller hello is not in the allowlist, so it
    # cannot lower them. A custom VadEndpointer instance (Python only) ignores
    # these and keeps the knobs it was built with.
    session_kwargs["min_delay_secs"] = merged.min_delay_secs
    session_kwargs["stop_silence_secs"] = merged.stop_silence_secs
    session_kwargs["first_flush_min_words"] = merged.first_flush_min_words
    # Pause trim and tempo default off. Always forward them so a per-call
    # hello and the agent config land on the same VoiceSession fields.
    session_kwargs["max_tts_pause_secs"] = merged.max_tts_pause_secs
    session_kwargs["tts_quiet_dbfs"] = merged.tts_quiet_dbfs
    session_kwargs["tts_tempo"] = merged.tts_tempo
    # Server-side only: not in the hello allowlist, so this is the agent's.
    if merged.tts_rhythm is not None and merged.tts_rhythm.enabled:
        session_kwargs["tts_rhythm"] = merged.tts_rhythm
    if merged.hangup_grace_secs is not None:
        session_kwargs["hangup_grace_secs"] = merged.hangup_grace_secs
    # Always: None is how a server turns keypad turns off.
    session_kwargs["dtmf_timeout_secs"] = merged.dtmf_timeout_secs
    if merged.turn_timeout_secs is not None:
        try:
            session_kwargs["turn_timeout_secs"] = float(merged.turn_timeout_secs)
        except (TypeError, ValueError):
            logger.warning("voice_ws_bad_turn_timeout_secs", value=repr(merged.turn_timeout_secs))
    if merged.entity_patience:
        session_kwargs["entity_patience"] = True
        session_kwargs["phone_fragment_grace_secs"] = merged.phone_fragment_grace_secs
    session_kwargs["entity_patience_secs"] = merged.entity_patience_secs
    # Server-side only: not in the hello allowlist, so this is the agent's.
    if merged.keyterms_from_call:
        session_kwargs["keyterms_from_call"] = True
    if merged.turn_timeout_fallback is not None:
        # "" disables the spoken apology; None means "VoiceSession default".
        session_kwargs["turn_timeout_fallback"] = str(merged.turn_timeout_fallback)
    if playback_tracker is not None:
        session_kwargs["playback_tracker"] = playback_tracker
    if call_context:
        session_kwargs["call_context"] = call_context
    # Server config only: which call fields reach the model is the operator's call, not the caller's.
    if defaults.prompt_call_context_keys:
        session_kwargs["prompt_call_context_keys"] = list(defaults.prompt_call_context_keys)
    if parent_run_id:
        session_kwargs["parent_run_id"] = parent_run_id
    # Server config only, like recording: ``events`` is not client-settable, so
    # a browser cannot let itself post notify frames into the call.
    if defaults.events is not None:
        session_kwargs["announce_background_results"] = defaults.events.announce_background_results
        session_kwargs["client_events"] = defaults.events.client_notify
        session_kwargs["on_busy"] = defaults.events.on_busy
    session_kwargs["speculative_generation"] = merged.speculative_generation
    if merged.reply_language is not None:
        session_kwargs["reply_language"] = merged.reply_language

    recorder_id, recorder = _build_recorder(defaults, sample_rate=int(merged.sample_rate))
    if recorder is not None:
        session_kwargs["session_id"] = recorder_id
        session_kwargs["recorder"] = recorder

    session = VoiceSession(
        agent=runnable,
        stt=stt,
        tts=tts,
        audio_input=audio_in,
        audio_output=audio_out,
        turn_detector=turn_detector,
        vad_endpointing=vad_endpointing,
        model=model_override,
        **session_kwargs,
    )
    # The same transcriber again, for the person the call may be handed to (``VoiceSession.listen``).
    session.person_stt_factory = lambda: _resolve_configured_stt(stt_provider, stt_model_requested)
    meta = {
        "session_id": session.session_id,
        "stt_provider": stt_provider,
        "stt_model": stt_model,
        "tts_provider": tts_provider,
        "model": llm_model,
        "turn_detector": turn_detector_label,
        "direction": direction,
        # Server config, not client-settable. Phase 1: the browser mixes this
        # locally (fetch /voice/ambience/current); nothing is mixed server-side.
        "ambient": (
            {"source": defaults.ambient.source, "volume": defaults.ambient.volume} if defaults.ambient else None
        ),
    }
    if session.parent_run_id:
        # Lets the client confirm which conversation this call joined.
        meta["parent_run_id"] = session.parent_run_id
    return session, meta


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
    from ..voice.language import _LANGUAGE_NAMES as reply_names

    key = c.lower().replace("_", "-").split("-")[0]
    return _LANGUAGE_NAMES.get(key) or reply_names.get(key, c)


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


def live_language_tag(merged: VoiceConfig) -> str | None:
    """The tag the voice model is told to speak, by the rule every pipeline uses.

    ``reply_language`` wins over ``language`` (:func:`resolve_reply_language`):
    a tag pins it, ``"follow"`` leaves the model to match the caller. A
    ``reply_language`` that does not parse is ignored here, as the hello's is.
    """
    from ..voice.language import resolve_reply_language

    try:
        return resolve_reply_language(merged.reply_language, merged.language)
    except (TypeError, ValueError):
        return resolve_reply_language(None, merged.language)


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


def _build_recorder(defaults: VoiceConfig, *, sample_rate: int) -> tuple[str | None, Any]:
    """``(session_id, CallRecorder)`` from server recording config, or ``(None, None)``.

    Call recording is read from *server* config only — env (per session,
    CRIU-safe) under ``runnable.voice_config["recording"]`` (user keys win).
    ``recording`` is not in CLIENT_SETTABLE_VOICE_FIELDS: a browser must not
    be able to switch recording on or off. The uuid7 minted here is the
    session's identity: file stem, manifest ``session_id`` and the platform
    upload path all derive from it. Shared by the cascaded and live builders.
    """
    user_recording = defaults.recording
    recording_data = {
        **_recording_config_from_env(),
        **(user_recording.model_dump(include=user_recording.model_fields_set) if user_recording else {}),
    }
    if not recording_data.get("dir"):
        return None, None
    try:
        from uuid_extensions import uuid7

        from ..voice.recording import CallRecorder

        recording_cfg = RecordingConfig(**recording_data)
        on_saved = recording_cfg.on_saved
        if on_saved is None and os.environ.get("TIMBAL_VOICE_RECORDING_UPLOAD") == "platform":
            from .recording_upload import platform_recording_upload_hook

            on_saved = platform_recording_upload_hook()
        session_id = uuid7(as_type="hex")
        recorder = CallRecorder(
            Path(recording_cfg.dir) / f"{session_id}.mp3",
            sample_rate=sample_rate,
            layout=recording_cfg.layout,
            bitrate_kbps=recording_cfg.bitrate_kbps,
            on_saved=on_saved,
            meta={k: v for env_key, k in _RECORDING_IDENTITY_ENV if (v := os.environ.get(env_key))} or None,
        )
        return session_id, recorder
    except ImportError:
        logger.warning("voice_recording_unavailable", hint="call recording requires timbal[voice] (av + numpy)")
    except Exception as e:
        # A misconfigured recorder must not take voice down with it.
        logger.error("voice_recording_setup_failed", error=str(e), exc_info=True)
    return None, None


def default_live_instructions(runnable: Any, *, max_tools: int = LIVE_TOOL_LIMIT) -> str:
    """The recommended GPT-Live prompt skeleton, with the delegation policy built from the Agent's tools.

    Follows OpenAI's structure (role → backchannel policy → interruption policy →
    delegation policy with the three labels). The live model has a small context
    window and is the *mouth*: procedures stay in the Agent's system prompt. Tool
    names/descriptions are listed as capabilities so the model knows *when* to
    hand off — they are not call instructions. ``ToolSet``s (MCP servers, runtime
    tool sources) have no static list and are summarised generically.
    """
    caps: list[str] = []
    dynamic = False
    for t in getattr(runnable, "tools", None) or []:
        name = getattr(t, "name", None)
        if not isinstance(name, str) or not name:
            dynamic = True
            continue
        if name.startswith(("get_background_task", "list_background_tasks", "cancel_background_task", "read_")):
            continue
        caps.append(live_tool_line(t))
    extra = len(caps) - max_tools
    caps = caps[:max_tools]
    if extra > 0:
        caps.append(f"- …and {extra} more")
    if dynamic or not caps:
        caps.append("- Look up information and take actions on the caller's behalf.")
    tools_block = "\n".join(caps)
    return (
        "You are the voice of an assistant. Speak warmly and naturally, at an unhurried pace. Be clear and "
        "direct, not overly cheerful. If the user is frustrated, acknowledge it briefly and focus on the next "
        "helpful step. One or two short sentences per reply; no lists.\n\n"
        "Backchannel policy: Use moderate backchannels. Acknowledge naturally without competing with the main "
        "response.\n\n"
        "Interruption policy: Stop speaking when the user interrupts. Listen to what they say.\n\n"
        "Delegation policy:\n"
        f"Backend tools:\n{tools_block}\n\n"
        "Delegate to the backend when:\n"
        "- The request needs a backend capability, account data, or careful reasoning.\n"
        "- A correction changes work already requested.\n\n"
        "Do not delegate to the backend when:\n"
        "- You can answer from the conversation or a still-current result.\n"
        "- You need a brief clarification to understand the request.\n\n"
        "Delegate before giving an answer that depends on backend work. Do not guess the result while waiting; "
        "tell the caller briefly that you are checking. Relay backend results in your own words. Never invent "
        "facts or claim an action succeeded before the backend confirms it."
    )


def live_instructions_for(runnable: Any, merged: VoiceConfig) -> str:
    """``live_instructions`` (client/agent) or the tool-aware default, plus the language rule."""
    base = (merged.live_instructions or "").strip() or default_live_instructions(runnable)
    rule = live_language_rule(live_language_tag(merged))
    if rule:
        base += f"\n\n{rule} If a name is unclear, ask how to spell it."
    return base


# Kept for callers/tests that import the old constant; the tool-aware builder supersedes it.
_DEFAULT_LIVE_INSTRUCTIONS = default_live_instructions(None)


def _build_live_session(
    runnable: Any,
    defaults: VoiceConfig,
    merged: VoiceConfig,
    client_config: dict[str, Any],
    *,
    call_context: dict[str, Any] | None,
    parent_run_id: str | None,
    paced: bool,
) -> tuple[Any, dict[str, Any]]:
    """``pipeline="live"``: GPT-Live full duplex, the Agent answers delegations.

    No STT/TTS/turn detector: the model owns the mouth, ears and turn-taking;
    ``turn_detector`` / ``vad_endpointing`` / ``filler`` / ``user_idle`` /
    ``turn_timeout_*`` do not apply. ``greeting`` text becomes an opener
    instruction. The playback-ack protocol is accepted and ignored (nothing to
    truncate: what was voiced is the transcript).
    """
    from ..voice.openai_live import LiveSession, OpenAILiveClient, resolve_live_audio_format
    from ..voice.providers import AudioInputConfig, AudioOutputConfig

    raw_model = merged.model
    model_override = raw_model.strip() if isinstance(raw_model, str) and "/" in raw_model.strip() else None
    llm_model = model_override or (str(runnable.model) if isinstance(getattr(runnable, "model", None), str) else None)
    direction = client_call_direction(client_config)
    greeting_cfg = greeting_for_direction(merged, outbound=direction == "outbound")
    greeting: str | None = None
    language_tag = live_language_tag(merged)
    lang = live_language_name(language_tag)
    if greeting_cfg is not None:
        text = (greeting_cfg.text or "").strip()
        instructions = (getattr(greeting_cfg, "instructions", None) or "").strip()
        if text:
            greeting = f"Open the conversation with this greeting (adapt naturally, keep the meaning): {text}"
        elif instructions:
            # GPT-Live openers are instructions by nature — pass them through.
            greeting = instructions
        else:
            greeting = "Greet the caller briefly and ask how you can help."
        if lang:
            # Docs: the opener should carry the language rule — the model must not
            # infer it from a name or number before anyone spoke.
            variant = live_language_variant(language_tag)
            accent = f" Use the accent and vocabulary of {variant}." if variant else ""
            greeting = f"Speak {lang}.{accent} {greeting}"

    # WS hello is often 16 kHz (RNNoise). LiveKit/WebRTC resample, so pin 24 kHz
    # — GPT-Live's native rate, the one the probe actually spoke and heard.
    # drop_silence is a WS bandwidth trick; a paced track needs the 1x stream
    # including zeros or the source underruns into digital silence and the
    # browser plays nothing.
    # Paced transports exchange PCM16 here, even when the carrier uses G.711.
    # Only a raw WebSocket can pass G.711 frames directly to the live model.
    rate, encoding = resolve_live_audio_format(merged.sample_rate, merged.encoding, paced=paced)
    live_instructions = live_instructions_for(runnable, merged)
    eagerness = merged.live_speech_eagerness
    if eagerness is not None and eagerness not in ("low", "medium", "high"):
        # A hello is not re-validated (model_copy): one bad knob must not end the call.
        logger.info("voice_client_live_speech_eagerness_invalid")
        eagerness = defaults.live_speech_eagerness
    client = OpenAILiveClient(
        model=merged.live_model,
        instructions=live_instructions,
        voice=merged.live_voice,
        sample_rate=rate,
        encoding=encoding,
        speech_eagerness=eagerness,
    )
    client.session_config()  # validate the audio format now, not on the first frame

    logger.info(
        "voice_session_config",
        pipeline="live",
        live_model=merged.live_model,
        live_voice=merged.live_voice,
        language=lang,
        language_tag=language_tag,
        speech_eagerness=eagerness,
        live_instructions_chars=len(live_instructions),
        live_instructions_custom=bool((merged.live_instructions or "").strip()),
        sample_rate=rate,
        model=llm_model,
        direction=direction,
        greeting=(greeting or "")[:80] or None,
    )
    # Recorder at the wire rate: both directions are 1x-paced PCM at ``rate``.
    live_kwargs: dict[str, Any] = {}
    recorder_id, recorder = _build_recorder(defaults, sample_rate=rate)
    if recorder is not None:
        live_kwargs["session_id"] = recorder_id
        live_kwargs["recorder"] = recorder
    session = LiveSession(
        client,
        runnable,
        audio_input=AudioInputConfig(sample_rate=rate, encoding=encoding),
        audio_output=AudioOutputConfig(sample_rate=rate, encoding=encoding),
        model=model_override,
        parent_run_id=parent_run_id,
        drop_silence=not paced,
        greeting=greeting,
        call_context=call_context,
        # Server config only, as on the cascaded pipeline: which call fields reach
        # the model is the operator's call, not the caller's.
        prompt_call_context_keys=list(defaults.prompt_call_context_keys or []),
        # The backend answers in the language the voice model speaks: its text is
        # relayed, and a reply in another language gets translated on the fly.
        reply_language=language_tag,
        hangup_grace_secs=merged.hangup_grace_secs,
        dtmf_timeout_secs=merged.dtmf_timeout_secs,
        **live_kwargs,
    )
    meta: dict[str, Any] = {
        "session_id": session.session_id,
        "live_session_id": None,  # GPT-Live's id, known after connect → session_started payload
        "pipeline": "live",
        "live_model": merged.live_model,
        "live_voice": merged.live_voice,
        "language": lang,
        "language_tag": language_tag,
        "stt_provider": None,
        "stt_model": None,
        "tts_provider": None,
        "model": llm_model,
        "turn_detector": None,
        "direction": direction,
        "ambient": (
            {"source": defaults.ambient.source, "volume": defaults.ambient.volume} if defaults.ambient else None
        ),
    }
    if parent_run_id:
        meta["parent_run_id"] = parent_run_id
    return session, meta


def event_to_payloads(event: Any, session: Any, meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Map one ``VoiceSessionEvent`` to the JSON payloads a transport sends.

    Shared by the WebSocket handler and the WebRTC data channel — the wire
    format is identical. ``AudioOutput`` is serialized as base64 here; a paced
    transport (WebRTC) intercepts it *before* calling this and feeds the PCM
    to its audio track instead.

    ``meta`` is the dict from :func:`build_voice_session`, extended by the
    transport with its own keys (``transport``, ``playback_acks``).
    """
    from ..voice import (
        AgentApproval,
        AgentInteraction,
        AgentStatus,
        AgentTextDelta,
        AgentTextDone,
        AudioOutput,
        BackchannelSpoken,
        DelegationCreated,
        DelegationResult,
        EventTurnStarted,
        FillerSpoken,
        SessionEnded,
        SessionError,
        SessionInterrupted,
        SessionStarted,
        TranscriptCommitted,
        TranscriptPartial,
        TurnMetricsEvent,
        VoiceUsageEvent,
    )

    if isinstance(event, SessionStarted):
        payload = {
            "type": "session_started",
            **meta,
            # The endpointer arms during session startup (before this event
            # is emitted), so this reflects the real state — not the
            # requested config. Absent on the live pipeline (no endpointer).
            "vad_endpointing": getattr(session, "_endpointer", None) is not None,
        }
        if meta.get("pipeline") == "live":
            # ``session_id`` is ours (recording/manifest/upload key); GPT-Live's
            # own id is only known after connect.
            payload["live_session_id"] = getattr(session, "live_session_id", None)
        return [payload]
    if isinstance(event, DelegationCreated):
        return [{"type": "delegation_created", "delegation_id": event.delegation_id, "prompt": event.prompt}]
    if isinstance(event, DelegationResult):
        return [event.model_dump()]
    if isinstance(event, TranscriptPartial | TranscriptCommitted):
        payload: dict[str, Any] = {"type": event.type, "text": event.text}
        if event.replace:
            payload["replace"] = True
        return [payload]
    if isinstance(event, AgentStatus):
        return [{"type": "agent_status", "text": event.text}]
    if isinstance(event, AgentInteraction | AgentApproval):
        # ``input``/``payload`` are ``Any`` — the runnable's validated input can hold
        # a File or any other model. ``dump_value`` in json mode stringifies whatever
        # json.dumps would choke on, so a transport can never fail to send a
        # suspension (which would look exactly like not emitting one). Same coercion
        # the SSE path applies to the underlying run event.
        return [dump_value(event.model_dump(), mode="json")]
    if isinstance(event, FillerSpoken):
        return [{"type": "filler", "text": event.text}]
    if isinstance(event, BackchannelSpoken):
        return [{"type": "backchannel", "text": event.text, "reason": event.reason}]
    if isinstance(event, EventTurnStarted):
        return [
            {
                "type": "event_turn_started",
                "task_ids": event.task_ids,
                "event_ids": event.event_ids,
                "keys": event.keys,
                "urgent": event.urgent,
            }
        ]
    if isinstance(event, AgentTextDelta):
        payload = {"type": "agent_text_delta", "text": event.text}
        if event.continues:
            payload["continues"] = True
        return [payload]
    if isinstance(event, AgentTextDone):
        # run_id → parent_id on POST /stream continues this conversation on
        # another transport. None for text with no run behind it (greeting,
        # realtime) — kept in the payload so the shape is stable.
        return [{"type": "agent_text_done", "text": event.text, "run_id": event.run_id}]
    if isinstance(event, AudioOutput):
        return [{"type": "audio", "data": base64.b64encode(event.data).decode("ascii")}]
    if isinstance(event, VoiceUsageEvent):
        return [event.model_dump(mode="json")]
    if isinstance(event, TurnMetricsEvent):
        return [{"type": "metrics", "metrics": event.metrics.model_dump()}]
    if isinstance(event, SessionInterrupted):
        return [{"type": "interrupted", "heard_text": event.heard_text}]
    if isinstance(event, SessionError):
        return [{"type": "error", "message": event.message}]
    if isinstance(event, SessionEnded):
        # Entries carry absolute wall-clock timestamps; offset_ms (relative to
        # started_at) saves every client the subtraction — it's what a
        # conversation-review UI actually renders.
        started_at = getattr(session, "started_at", None)
        entries = []
        for e in session.transcript:
            d = e.model_dump()
            if started_at is not None:
                d["offset_ms"] = max(0, round((e.timestamp - started_at) * 1000))
            entries.append(d)
        transcript_payload: dict[str, Any] = {"type": "session_transcript", "entries": entries}
        if started_at is not None:
            transcript_payload["started_at"] = started_at
        return [transcript_payload, {"type": "session_ended"}]
    return []


@router.websocket("/ws")
async def voice_ws(ws: WebSocket) -> None:
    from ..core.agent import Agent

    await ws.accept()
    logger.info("voice_ws_connected")

    runnable = ws.app.state.runnable
    if not isinstance(runnable, Agent):
        logger.error("voice_ws_rejected", reason="runnable is not an Agent", type=type(runnable).__name__)
        await ws.close(code=1008, reason="Voice requires an Agent runnable")
        return

    # 1013 (Try Again Later) rather than 1008: the client is not wrong, this
    # process is full. On a single-session box the guard below is the real
    # limit and this never fires.
    if not acquire_session_slot():
        logger.warning("voice_ws_rejected", reason="server at voice session capacity")
        await ws.close(code=1013, reason="Server is at its voice session capacity")
        return

    guard = getattr(ws.app.state, "single_session_guard", None)
    if guard is None:
        try:
            await _serve_voice_ws(ws, runnable)
        finally:
            release_session_slot()
        return

    if not guard.claim():
        logger.info("voice_ws_rejected", reason="single-session server already served its session")
        release_session_slot()
        await ws.close(code=1008, reason="Single-session server: a voice session was already served")
        return
    # On this transport the socket *is* the media connection.
    guard.mark_connected()
    try:
        await _serve_voice_ws(ws, runnable)
    finally:
        release_session_slot()
        # However the session ended — including an exception in the handshake
        # or session build — this socket was the one session. Without this,
        # a failure between claim() (idle timer disarmed) and the session's
        # own teardown would leave the process alive forever.
        await guard.finish()


async def _serve_voice_ws(ws: WebSocket, runnable: Any) -> None:
    """One WebSocket voice session: hello → session → events, until close."""
    from ..voice import SessionInterrupted, VoiceSessionEvent

    audio_queue: asyncio.Queue[bytes] = asyncio.Queue()

    # Read the config hello. Protocol frames ("playback" acks, "audio",
    # "mic_change") can race ahead of it; the hello is the only JSON message
    # *without* a "type" field, so skip typed frames — however many arrive —
    # until the hello shows up or the 2s deadline passes (a swallowed hello
    # silently drops sample_rate / turn_detector overrides). A *binary* first
    # frame means a client that streams raw PCM without a hello: start with
    # defaults immediately instead of burning the deadline.
    config: dict = {}
    deadline = time.monotonic() + 2.0
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            first = await asyncio.wait_for(ws.receive(), timeout=remaining)
            if "text" in first and first["text"]:
                # Per-frame errors (invalid JSON, malformed audio payload) must
                # not end the scan: a valid hello may still be in flight.
                try:
                    data = json.loads(first["text"])
                except ValueError as e:
                    logger.warning("voice_ws_bad_handshake_frame", error=str(e))
                    continue
                if isinstance(data, dict) and data.get("type") is not None:
                    if data.get("type") == "audio":
                        try:
                            await audio_queue.put(base64.b64decode(data["data"]))
                        except (KeyError, TypeError, ValueError) as e:
                            logger.warning("voice_ws_bad_handshake_frame", error=str(e))
                    # Playback acks before any TTS audio carry no information.
                    continue
                config = data if isinstance(data, dict) else {}
            elif "bytes" in first and first["bytes"]:
                await audio_queue.put(first["bytes"])
            break
    except TimeoutError:
        pass
    except Exception as e:
        logger.warning("voice_ws_first_frame_error", error=str(e))

    defaults: VoiceConfig = getattr(ws.app.state, "voice_config", None) or VoiceConfig()
    session, meta = build_voice_session(
        runnable,
        defaults,
        config,
        call_context=client_call_context(config),
        parent_run_id=client_parent_run_id(config),
    )
    meta = {
        "playback_acks": "ignored" if meta.get("pipeline") == "live" else "recommended",
        "transport": "websocket",
        **meta,
    }
    session.recording_meta = meta

    async def _recv_loop() -> None:
        """Read frames from the browser and feed PCM into the audio queue."""
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if "bytes" in msg and msg["bytes"]:
                    await audio_queue.put(msg["bytes"])
                elif "text" in msg and msg["text"]:
                    data = json.loads(msg["text"])
                    if data.get("type") == "audio":
                        await audio_queue.put(base64.b64decode(data["data"]))
                    elif data.get("type") == "playback":
                        # Cumulative ms of TTS audio the client actually played.
                        # No playback tracker on the live pipeline: nothing to truncate.
                        playback = getattr(session, "playback", None)
                        if playback is not None:
                            try:
                                playback.on_playback_ack(float(data["played_ms"]))
                            except (KeyError, TypeError, ValueError):
                                logger.debug("voice_ws_bad_playback_ack", data=str(data)[:120])
        except WebSocketDisconnect:
            pass
        finally:
            await audio_queue.put(b"")
            # Client is gone (disconnect / receive error): end the session now.
            # Without this the session lingers until the STT provider times out
            # on silence (~15s with ElevenLabs), delaying teardown and leaking
            # agent turns into the void. Idempotent when already closed.
            await session.close()

    async def _mic_stream():
        """Yield PCM chunks from the browser mic (echo-cancelled by getUserMedia)."""
        while True:
            chunk = await audio_queue.get()
            if not chunk:
                break
            yield chunk

    def _send_failed_is_benign(exc: BaseException) -> bool:
        msg = str(exc).lower()
        if "unexpected asgi message" in msg and "websocket.send" in msg:
            return True
        if "websocket.close" in msg and "after" in msg:
            return True
        return False

    async def _send_json(data: dict) -> None:
        # Note: ``ws.state`` is Starlette's request-scoped :class:`starlette.datastructures.State`,
        # not a WebSocketState enum — never use it to gate sends.
        try:
            await ws.send_json(data)
        except Exception as e:
            if _send_failed_is_benign(e):
                logger.debug("voice_ws_send_skipped_closed", msg_type=data.get("type"))
                return
            logger.warning("voice_ws_send_failed", error=str(e), msg_type=data.get("type"))

    # One-time per session: an interruption without any playback acks means the
    # heard-text truncation ran on the wall-clock estimate only.
    warned_ack_degraded = False

    async def _handle(event: VoiceSessionEvent) -> None:
        """Forward session events to the browser over WebSocket."""
        nonlocal warned_ack_degraded
        playback = getattr(session, "playback", None)
        if (
            isinstance(event, SessionInterrupted)
            and not warned_ack_degraded
            and playback is not None
            and not playback.ack_received
        ):
            warned_ack_degraded = True
            logger.warning(
                "voice_ws_truncation_degraded",
                hint="client sent no playback acks before a barge-in; heard-text "
                "truncation used the wall-clock estimate. Send "
                '{"type": "playback", "played_ms": ...} every ~250ms while audio plays.',
            )
        for payload in event_to_payloads(event, session, meta):
            await _send_json(payload)

    recv_task = asyncio.create_task(_recv_loop())
    try:
        async with aclosing(session.run(_mic_stream())) as event_iter:
            async for event in event_iter:
                await _handle(event)
    finally:
        if not recv_task.done():
            recv_task.cancel()
        await asyncio.gather(recv_task, return_exceptions=True)
        try:
            await session.close()
        except Exception as e:
            logger.debug("voice_session_close_suppressed", error=str(e))
        logger.info("voice_ws_disconnected")
    # Returning from the ASGI handler without a close frame looks like a network failure
    # to a client still listening after session_ended. The peer may already have left.
    with suppress(WebSocketDisconnect, RuntimeError, OSError):
        await ws.close()
