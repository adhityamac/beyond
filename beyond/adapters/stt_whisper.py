"""Faster-Whisper STT adapter implementing ``beyond.ports.STT``."""

from __future__ import annotations

from typing import Any

import numpy as np

from beyond.core.types import Audio


def transcribe(
    model: Any,
    audio: np.ndarray | None,
    sample_rate: int = 16000,
    beam: int = 1,
    **kw: Any,
) -> str:
    """Transcribe ``audio`` using ``model`` if at least 0.4s long."""
    if audio is None or len(audio) < sample_rate * 0.4:
        return ""
    if model is None:
        raise RuntimeError("STT model is not loaded")
    segs, _ = model.transcribe(
        audio,
        vad_filter=True,
        beam_size=beam,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        **kw,
    )
    return " ".join(s.text.strip() for s in segs).strip()


class WhisperSTTAdapter:
    """Thin ``beyond.ports.STT`` adapter wrapping ``transcribe``."""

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
        return transcribe(
            self.model,
            samples,
            sample_rate=sr,
            beam=self.beam,
            **kw,
        )
