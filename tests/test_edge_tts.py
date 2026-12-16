"""
Free Microsoft voice: TTS through Edge neural voices (edge-tts).

Nexy's voice replies default to the free, keyless Microsoft Edge neural
voices. Failures surface as SpeechSynthesisUnavailable so the session's
text-reply fallback kicks in, and the Groq Orpheus path stays selectable
via VOICE_TTS_PROVIDER.
"""

import asyncio
from types import SimpleNamespace

import pytest


class FakeCommunicate:
    """Stand-in for edge_tts.Communicate with a scripted stream."""

    chunks = [{"type": "audio", "data": b"MP3"}]
    fail = False
    calls = []

    def __init__(self, text, voice, rate="+0%"):
        FakeCommunicate.calls.append({"text": text, "voice": voice, "rate": rate})

    async def stream(self):
        if FakeCommunicate.fail:
            raise RuntimeError("403 Forbidden")
        for chunk in FakeCommunicate.chunks:
            yield chunk


@pytest.fixture(autouse=True)
def _reset_fake(monkeypatch):
    FakeCommunicate.chunks = [{"type": "audio", "data": b"MP3"}]
    FakeCommunicate.fail = False
    FakeCommunicate.calls = []
    monkeypatch.setattr(
        "media.speech.edge_tts",
        SimpleNamespace(Communicate=FakeCommunicate),
    )
    yield


def test_edge_rate_mapping(monkeypatch):
    from media.speech import EdgeSpeech
    from utils.settings import settings

    monkeypatch.setattr(settings, "voice_tts_speed", 1.0)
    assert EdgeSpeech._rate() == "+0%"

    monkeypatch.setattr(settings, "voice_tts_speed", 1.25)
    assert EdgeSpeech._rate() == "+25%"

    monkeypatch.setattr(settings, "voice_tts_speed", 0.8)
    assert EdgeSpeech._rate() == "-20%"


def test_edge_voice_fallback_for_orpheus_names(monkeypatch):
    from media.speech import EdgeSpeech
    from utils.settings import settings

    monkeypatch.setattr(settings, "voice_tts_voice", "hannah")

    assert EdgeSpeech()._voice() == EdgeSpeech.DEFAULT_VOICE

    monkeypatch.setattr(settings, "voice_tts_voice", "en-US-JennyNeural")

    assert EdgeSpeech()._voice() == "en-US-JennyNeural"

    monkeypatch.setattr(settings, "voice_tts_voice", "")

    assert EdgeSpeech()._voice() == EdgeSpeech.DEFAULT_VOICE


def test_edge_synthesize_collects_audio(monkeypatch):
    from media.speech import EdgeSpeech
    from utils.settings import settings

    monkeypatch.setattr(settings, "voice_tts_voice", "en-IN-NeerjaNeural")
    monkeypatch.setattr(settings, "voice_tts_speed", 1.1)
    FakeCommunicate.chunks = [
        {"type": "audio", "data": b"aa"},
        {"type": "WordBoundary", "offset": 1},
        {"type": "audio", "data": b"bb"},
    ]

    audio = asyncio.run(EdgeSpeech().synthesize("hello there"))

    assert audio == b"aabb"
    assert FakeCommunicate.calls == [
        {"text": "hello there", "voice": "en-IN-NeerjaNeural", "rate": "+10%"}
    ]


def test_edge_synthesize_failure_is_unavailable(monkeypatch):
    from media.speech import (
        EdgeSpeech,
        SpeechModelAccessError,
        SpeechSynthesisUnavailable,
    )

    FakeCommunicate.fail = True

    with pytest.raises(SpeechSynthesisUnavailable) as raised:
        asyncio.run(EdgeSpeech().synthesize("hello there"))

    error = raised.value

    assert isinstance(error, SpeechModelAccessError)
    assert error.operation == "tts"
    assert error.model == "edge-tts"


def test_edge_synthesize_empty_audio_is_unavailable():
    from media.speech import EdgeSpeech, SpeechSynthesisUnavailable

    FakeCommunicate.chunks = [{"type": "WordBoundary", "offset": 1}]

    with pytest.raises(SpeechSynthesisUnavailable):
        asyncio.run(EdgeSpeech().synthesize("hello there"))


def test_speech_dispatches_to_edge_provider(monkeypatch):
    from media.speech import EdgeSpeech, Speech
    from utils.settings import settings

    monkeypatch.setattr(settings, "groq_api_key", "gsk-test")
    monkeypatch.setattr(settings, "voice_tts_provider", "edge")

    seen = []

    async def fake_synthesize(self, text):
        seen.append(text)
        return b"edge-mp3"

    monkeypatch.setattr(EdgeSpeech, "synthesize", fake_synthesize)

    speech = Speech()

    assert asyncio.run(speech.synthesize("hi")) == b"edge-mp3"
    assert seen == ["hi"]


def test_speech_rejects_unknown_provider(monkeypatch):
    from media.speech import Speech
    from utils.settings import settings

    monkeypatch.setattr(settings, "groq_api_key", "gsk-test")
    monkeypatch.setattr(settings, "voice_tts_provider", "azure")

    speech = Speech()

    with pytest.raises(RuntimeError, match="Unsupported VOICE_TTS_PROVIDER"):
        asyncio.run(speech.synthesize("hi"))


def test_default_tts_provider_is_the_free_microsoft_voice():
    from utils.settings import settings

    assert settings.voice_tts_provider == "edge"


def test_edge_outage_notice_names_microsoft(monkeypatch):
    from commands.voice import VoiceSession
    from media.speech import SpeechSynthesisUnavailable
    from utils.settings import settings

    monkeypatch.setattr(settings, "voice_tts_text_fallback", True)

    session = object.__new__(VoiceSession)
    session.tts_available = True
    session.speech_access_notice_key = None
    notices = []

    async def notice(text):
        notices.append(text)

    session._notice = notice

    asyncio.run(
        session._notice_speech_access_error(SpeechSynthesisUnavailable("edge-tts"))
    )

    assert len(notices) == 1
    assert "Edge speech endpoint" in notices[0]
    assert "Groq denied" not in notices[0]
