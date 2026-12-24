"""timbal.voice — voice pipeline: VoiceSession, STT/TTS ABCs, turn detection, metrics, and provider implementations."""

from .call import CallControl, call_context, current_call_control
from .config import (
    AdaptiveTempoConfig,
    AmbientAudioConfig,
    AudioTagsConfig,
    BackchannelConfig,
    FillerConfig,
    GreetingConfig,
    HesitationConfig,
    RecordingConfig,
    SpeculativeGeneration,
    SpeechRhythm,
    UserIdleConfig,
    VoiceConfig,
    VoiceEventsConfig,
)
from .endpointing import (
    VadEndpointer,
    endpointing_delay,
)
from .eou import (
    AudioEouModel,
    EouPredictor,
    PunctuationEouPredictor,
    TextEouPredictor,
)
from .events import (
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
    TranscriptEntry,
    TranscriptPartial,
    VoiceSessionEvent,
    VoiceUsageEvent,
)
from .metrics import (
    TurnMetrics,
    TurnMetricsEvent,
)
from .playback import (
    BufferedPlaybackTracker,
    PlaybackTracker,
)
from .predictive_eou import (
    SpeechEouPredictor,
)
from .prompt import voice_prompt
from .providers import (
    AudioInputConfig,
    AudioOutputConfig,
    SpeakerSegment,
    SpeechToText,
    TextToSpeech,
    TranscriptEvent,
    TTSStream,
)
from .realtime import (
    RealtimeEvent,
    RealtimeModel,
    RealtimeSession,
)
from .remote_session import RemoteVoiceSession
from .session import VoiceSession, current_voice_session
from .turn_detection import (
    CommitAction,
    CommitDecision,
    HeuristicTurnDetector,
    LexicalTurnDetector,
    LocalAudioTurnDetector,
    PartialDecision,
    ProviderTurnDetector,
    RawTurnDetector,
    SemanticTurnDetector,
    TurnDetector,
    TurnState,
    resolve_turn_detector,
)


def __getattr__(name: str):
    # Lazy: importing smart_turn / namo / vad pulls numpy/onnxruntime /
    # transformers (timbal[voice] extra), which must not be required just to
    # import timbal.voice.
    if name in ("OpenAIRealtimeSTT", "OpenAIStreamTTS"):
        from . import openai

        return getattr(openai, name)
    if name in ("DeepgramFluxSTT", "DeepgramNovaSTT", "resolve_stt", "stt_provider_id"):
        from . import deepgram

        return getattr(deepgram, name)
    if name == "ElevenLabsRealtimeSTT":
        from .elevenlabs import ElevenLabsRealtimeSTT

        return ElevenLabsRealtimeSTT
    if name in ("MunsitStreamSTT", "MunsitStreamTTS"):
        from . import munsit

        return getattr(munsit, name)
    if name == "FishAudioStreamTTS":
        from .fish_audio import FishAudioStreamTTS

        return FishAudioStreamTTS
    if name in ("LiveSession", "LiveSessionSummary", "LiveTransport", "OpenAILiveClient", "TranscriptFragment"):
        from . import openai_live

        return getattr(openai_live, name)
    if name == "DeepgramStreamTTS":
        from .deepgram_tts import DeepgramStreamTTS

        return DeepgramStreamTTS
    if name == "SmartTurnEouModel":
        from .smart_turn import SmartTurnEouModel

        return SmartTurnEouModel
    if name == "NamoTextEouPredictor":
        from .namo import NamoTextEouPredictor

        return NamoTextEouPredictor
    if name == "SileroVad":
        from .vad import SileroVad

        return SileroVad
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "OpenAIRealtimeSTT",
    "OpenAIStreamTTS",
    "AgentApproval",
    "AgentInteraction",
    "AgentStatus",
    "AgentTextDelta",
    "AgentTextDone",
    "AmbientAudioConfig",
    "AudioEouModel",
    "AudioInputConfig",
    "AudioOutput",
    "AudioOutputConfig",
    "BufferedPlaybackTracker",
    "CallControl",
    "CommitAction",
    "CommitDecision",
    "DeepgramFluxSTT",
    "DeepgramNovaSTT",
    "DeepgramStreamTTS",
    "DelegationCreated",
    "DelegationResult",
    "ElevenLabsRealtimeSTT",
    "EouPredictor",
    "FillerConfig",
    "EventTurnStarted",
    "FillerSpoken",
    "FishAudioStreamTTS",
    "GreetingConfig",
    "AdaptiveTempoConfig",
    "AudioTagsConfig",
    "BackchannelConfig",
    "BackchannelSpoken",
    "HesitationConfig",
    "HeuristicTurnDetector",
    "LexicalTurnDetector",
    "LiveSession",
    "LiveSessionSummary",
    "LiveTransport",
    "LocalAudioTurnDetector",
    "MunsitStreamSTT",
    "MunsitStreamTTS",
    "NamoTextEouPredictor",
    "OpenAILiveClient",
    "PartialDecision",
    "PlaybackTracker",
    "ProviderTurnDetector",
    "RawTurnDetector",
    "PunctuationEouPredictor",
    "RealtimeEvent",
    "RealtimeModel",
    "RealtimeSession",
    "RecordingConfig",
    "SemanticTurnDetector",
    "SessionEnded",
    "SpeculativeGeneration",
    "SileroVad",
    "SessionError",
    "SessionInterrupted",
    "SessionStarted",
    "SmartTurnEouModel",
    "SpeakerSegment",
    "SpeechEouPredictor",
    "SpeechRhythm",
    "SpeechToText",
    "TextEouPredictor",
    "TextToSpeech",
    "TranscriptCommitted",
    "TranscriptEntry",
    "TranscriptEvent",
    "TranscriptFragment",
    "TranscriptPartial",
    "TTSStream",
    "TurnDetector",
    "TurnMetrics",
    "TurnMetricsEvent",
    "TurnState",
    "UserIdleConfig",
    "VadEndpointer",
    "VoiceConfig",
    "VoiceEventsConfig",
    "RemoteVoiceSession",
    "VoiceSession",
    "VoiceSessionEvent",
    "VoiceUsageEvent",
    "call_context",
    "current_call_control",
    "current_voice_session",
    "endpointing_delay",
    "voice_prompt",
    "resolve_stt",
    "resolve_turn_detector",
    "stt_provider_id",
]
