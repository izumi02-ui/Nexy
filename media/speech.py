"""Speech for Nexy: recognition via Groq Whisper, synthesis via the
configured provider - free Microsoft Edge neural voices (edge-tts) or
Groq Orpheus."""

from __future__ import annotations

import io
import re
import shutil
import wave
from functools import lru_cache

import edge_tts
from groq import AsyncGroq

from utils.settings import settings


VOICE_CONTEXT = """
You are speaking aloud in a Discord voice channel. Project Nexus may also be
called Nexy. Lead with the answer and keep the spoken reply natural, friendly,
and under 180 characters. Do not read Markdown syntax, raw URLs, citations,
code, or long lists aloud. Put additional detail in the text response.
""".strip()


class SpeechModelAccessError(RuntimeError):
    """Groq denied access to a configured speech model."""

    def __init__(
        self,
        model: str,
        *,
        code: str = "model_access_denied",
        operation: str = "speech",
    ):
        self.model = model
        self.code = code
        self.operation = operation
        super().__init__(f"Groq denied {operation} access to {model} ({code}).")


class SpeechModelTermsRequired(SpeechModelAccessError):
    """The configured Groq speech model is blocked pending terms acceptance."""

    def __init__(self, model: str, *, operation: str = "speech"):
        super().__init__(
            model,
            code="model_terms_required",
            operation=operation,
        )


class SpeechSynthesisUnavailable(SpeechModelAccessError):
    """A TTS provider failed to produce audio (blocked, throttled or empty).

    Kept a SpeechModelAccessError so the voice session's text-reply
    fallback treats it like any other TTS outage.
    """

    def __init__(self, model: str, *, code: str = "tts_unavailable"):
        self.model = model
        self.code = code
        self.operation = "tts"
        RuntimeError.__init__(
            self,
            f"Speech synthesis failed for {model} ({code}).",
        )


def _speech_error_text(error: Exception) -> str:
    """Collect Groq's message/body without exposing it to Discord users."""
    body = getattr(error, "body", None)
    response = getattr(error, "response", None)
    return f"{error!s} {body!r} {response!r}".casefold()


def _speech_error_code(error: Exception) -> str:
    """Extract a stable provider code without returning the raw response body."""
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        detail = body.get("error", body)
        if isinstance(detail, dict) and detail.get("code"):
            return str(detail["code"]).strip().casefold()

    detail = _speech_error_text(error)
    for candidate in (
        "model_terms_required",
        "permission_denied",
        "access_denied",
        "unauthorized",
        "forbidden",
    ):
        if candidate in detail:
            return candidate

    match = re.search(r"['\"]code['\"]\s*:\s*['\"]([^'\"]+)", detail)
    return match.group(1).casefold() if match else "model_access_denied"


def classify_speech_access_error(
    error: Exception,
    model: str,
    *,
    operation: str = "speech",
) -> SpeechModelAccessError | None:
    """Translate only provider permission/terms failures into safe exceptions."""
    detail = _speech_error_text(error)
    if "model_terms_required" in detail or "requires terms acceptance" in detail:
        return SpeechModelTermsRequired(model, operation=operation)

    status = getattr(error, "status_code", None)
    response = getattr(error, "response", None)
    status = status or getattr(response, "status_code", None)
    permission_markers = (
        "permission_denied",
        "permission denied",
        "access_denied",
        "access denied",
        "does not have access",
        "not authorized",
        "unauthorized",
        "forbidden",
        "model permission",
    )
    if status in {401, 403} or any(marker in detail for marker in permission_markers):
        return SpeechModelAccessError(
            model,
            code=_speech_error_code(error),
            operation=operation,
        )

    return None


def _raise_if_speech_access_denied(
    error: Exception,
    model: str,
    *,
    operation: str,
) -> None:
    classified = classify_speech_access_error(
        error,
        model,
        operation=operation,
    )
    if classified is not None:
        raise classified from error


def _raise_if_model_terms_required(error: Exception, model: str) -> None:
    """Backward-compatible helper retained for callers and regression tests."""
    classified = classify_speech_access_error(error, model)
    if isinstance(classified, SpeechModelTermsRequired):
        raise classified from error


def pcm_to_wav(pcm: bytes) -> bytes:
    """Wrap Discord's decoded 48 kHz stereo PCM in a WAV container."""
    destination = io.BytesIO()

    with wave.open(destination, "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(48_000)
        output.writeframes(pcm)

    return destination.getvalue()


@lru_cache(maxsize=1)
def ffmpeg_executable() -> str:
    """Use an explicit/system FFmpeg, then the wheel-bundled binary."""
    if settings.ffmpeg_path:
        return settings.ffmpeg_path

    system = shutil.which("ffmpeg")

    if system:
        return system

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(
            "FFmpeg is unavailable. Set FFMPEG_PATH or install imageio-ffmpeg."
        ) from error


class EdgeSpeech:
    """Free TTS through Microsoft's neural voices (the edge-tts client).

    No API key, no account, no character quota: the library speaks to the
    same endpoint Edge's "read aloud" uses. Output is MP3, which the FFmpeg
    playback path decodes just like the Groq WAV. The unofficial endpoint
    can throttle IPs, so failures surface as SpeechSynthesisUnavailable
    and the session falls back to a text reply.
    """

    MODEL_NAME = "edge-tts"
    DEFAULT_VOICE = "en-IN-NeerjaNeural"

    @staticmethod
    def _rate() -> str:
        percent = round((settings.voice_tts_speed - 1.0) * 100)
        return f"{percent:+d}%"

    def _voice(self) -> str:
        voice = (settings.voice_tts_voice or "").strip()

        if not voice.endswith("Neural"):
            return self.DEFAULT_VOICE

        return voice

    async def synthesize(self, text: str) -> bytes:
        if not text or len(text) > 2_500:
            raise ValueError("Edge speech input must contain 1-2500 characters.")

        communicate = edge_tts.Communicate(text, self._voice(), rate=self._rate())
        parts: list[bytes] = []

        try:
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    parts.append(chunk["data"])
        except Exception as error:  # noqa: BLE001 - endpoint/transport failures
            raise SpeechSynthesisUnavailable(self.MODEL_NAME) from error

        audio = b"".join(parts)

        if not audio:
            raise SpeechSynthesisUnavailable(self.MODEL_NAME)

        return audio


class Speech:
    """One reusable async client: STT through Groq Whisper, TTS through the
    configured provider (Microsoft Edge neural voices or Groq Orpheus)."""

    def __init__(self):
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is required for live voice chat.")

        self.client = AsyncGroq(api_key=settings.groq_api_key)
        self.edge = EdgeSpeech()

    async def transcribe(self, pcm: bytes) -> str:
        arguments = {
            "model": settings.voice_stt_model,
            "file": ("nexy-turn.wav", pcm_to_wav(pcm)),
            "response_format": "json",
            "temperature": 0.0,
        }

        if settings.voice_language:
            arguments["language"] = settings.voice_language

        try:
            response = await self.client.audio.transcriptions.create(**arguments)
        except Exception as error:  # noqa: BLE001 - translate provider configuration errors
            _raise_if_speech_access_denied(
                error,
                settings.voice_stt_model,
                operation="stt",
            )
            raise

        return (getattr(response, "text", "") or "").strip()

    async def synthesize(self, text: str) -> bytes:
        provider = settings.voice_tts_provider

        if provider == "edge":
            return await self.edge.synthesize(text)

        if provider != "groq":
            raise RuntimeError(
                f"Unsupported VOICE_TTS_PROVIDER: {provider}"
            )

        if not text or len(text) > 200:
            raise ValueError("Groq Orpheus speech input must contain 1-200 characters.")

        try:
            response = await self.client.audio.speech.create(
                model=settings.voice_tts_model,
                voice=settings.voice_tts_voice,
                input=text,
                response_format="wav",
                sample_rate=48_000,
                speed=settings.voice_tts_speed,
            )
        except Exception as error:  # noqa: BLE001 - translate provider configuration errors
            _raise_if_speech_access_denied(
                error,
                settings.voice_tts_model,
                operation="tts",
            )
            raise

        return await response.read()


# Backward-compatible name: older code and imports know this as GroqSpeech.
GroqSpeech = Speech
