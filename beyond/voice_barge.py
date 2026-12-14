"""Optional AEC hook and gated voice barge-in detection during TTS playback."""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import numpy as np

from beyond.vad import VoiceActivityDetector

__all__ = ["AECProcessor", "BargeInGate", "create_aec", "drain"]


def drain(q: Any) -> None:
    """Discard all currently queued items without blocking."""
    while True:
        try:
            q.get_nowait()
        except Exception:
            break


@runtime_checkable
class AECProcessor(Protocol):
    """Acoustic Echo Cancellation processor interface."""

    def process(self, chunk: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray: ...


def create_aec(sample_rate: int = 16000) -> Any | None:
    """Return an optional WebRTC/Windows AEC processor if installed, else ``None``."""
    for mod_name in ("webrtc_audio_processing", "speexdsp"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        factory = getattr(mod, "AudioProcessingModule", None) or getattr(mod, "EchoCanceller", None)
        if factory is not None:
            try:
                return factory(aec_type=2, enable_ns=False, enable_agc=False)
            except Exception:
                try:
                    return factory(sample_rate)
                except Exception:
                    return None
    return None


def _apply_aec(aec: Any, chunk: np.ndarray) -> np.ndarray | None:
    """Run ``aec`` on ``chunk``, returning ``None`` if AEC processing fails."""
    try:
        if hasattr(aec, "process"):
            return aec.process(chunk)
        if callable(aec):
            return aec(chunk)
    except Exception:
        return None
    return chunk


class BargeInGate:
    """Gates mic VAD during TTS playback using AEC, guard window, and elevated threshold."""

    def __init__(
        self,
        vad: VoiceActivityDetector,
        aec: Any = None,
        *,
        on_barge_in: Callable[[], None] | None = None,
        speaker: Any = None,
        barge_in_enabled: bool = True,
        require_aec: bool = True,
        vad_threshold: float = 0.85,
        rms_multiplier: float = 2.5,
        guard_window_s: float = 0.35,
        min_speech_blocks: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.vad = vad
        self.aec = aec
        self.on_barge_in = on_barge_in
        self.speaker = speaker
        self.barge_in_enabled = barge_in_enabled
        self.require_aec = require_aec
        self.vad_threshold = float(vad_threshold)
        self.rms_multiplier = float(rms_multiplier)
        self.guard_window_s = float(guard_window_s)
        self.min_speech_blocks = max(1, int(min_speech_blocks))
        self._clock = clock

        self._speaking = False
        self._tts_start_ts = 0.0
        self._consecutive = 0

    @property
    def speaking(self) -> bool:
        """Whether TTS playback is currently active."""
        return self._speaking

    def notify_tts_start(self) -> None:
        """Mark TTS playback as active and start the post-TTS guard window."""
        self._speaking = True
        self._tts_start_ts = self._clock()
        self._consecutive = 0
        self.vad.reset()

    def notify_tts_stop(self) -> None:
        """Mark TTS playback as inactive."""
        self._speaking = False
        self._consecutive = 0

    def is_active(self) -> bool:
        """Return ``True`` when voice barge-in monitoring is active."""
        if not self.barge_in_enabled or not self._speaking:
            return False
        if self.require_aec and self.aec is None:
            return False
        return True

    def _trigger(self) -> None:
        if self.speaker is not None:
            try:
                self.speaker.interrupt()
            except Exception:
                pass
        if self.on_barge_in is not None:
            try:
                self.on_barge_in()
            except Exception:
                pass

    def process_block(self, chunk: np.ndarray, speech_rms: float | None = None) -> bool:
        """Inspect one mic block during speaking; return ``True`` if barge-in triggered."""
        if not self.is_active():
            return False
        if self._clock() - self._tts_start_ts < self.guard_window_s:
            return False

        cleaned = _apply_aec(self.aec, chunk) if self.aec is not None else chunk
        if cleaned is None:
            return False

        base_rms = speech_rms if speech_rms is not None else self.vad.fallback_rms
        elevated_rms = float(base_rms) * self.rms_multiplier
        detected, score = self.vad.is_speech(cleaned, rms_threshold=elevated_rms)
        if getattr(self.vad, "using_onnx", False):
            is_speech = score >= self.vad_threshold
        else:
            is_speech = bool(detected)

        if not is_speech:
            self._consecutive = 0
            return False

        self._consecutive += 1
        if self._consecutive < self.min_speech_blocks:
            return False

        self._consecutive = 0
        self._trigger()
        return True
