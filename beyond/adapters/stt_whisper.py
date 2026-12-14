"""Faster-Whisper STT adapter implementing ``beyond.ports.STT``."""

from __future__ import annotations

from typing import Any

from beyond.core.types import Audio
from beyond.voice_in import transcribe as _voice_in_transcribe


class WhisperSTTAdapter:
    """Thin ``beyond.ports.STT`` adapter wrapping ``beyond.voice_in.transcribe``."""

    def __init__(
        self,
        model: Any,
        sample_rate: int = 16000,
        beam: int = 3,
    ) -> None:
        self.model = model
        self.sample_rate = sample_rate
        self.beam = beam

    def transcribe(self, audio: Any, *, language: str = "en") -> str:
        """Transcribe ``audio`` (raw ndarray or ``Audio``) to text."""
        if isinstance(audio, Audio):
            samples = audio.samples
            sr = audio.sample_rate
        else:
            samples = audio
            sr = self.sample_rate

        kw: dict[str, Any] = {}
        if language:
            kw["language"] = language
        return _voice_in_transcribe(
            self.model,
            samples,
            sample_rate=sr,
            beam=self.beam,
            **kw,
        )
