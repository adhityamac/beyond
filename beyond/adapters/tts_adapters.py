"""TTS adapters (Kokoro local neural, Edge online, Windows SAPI) implementing ``beyond.ports.TTS``."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import miniaudio
import numpy as np

from beyond.core.text import clean_for_speech
from beyond.core.types import Audio
from beyond.ports import Net
from beyond.tts_synth import (
    AudioData,
    fetch_edge_audio,
    synthesize_local_neural,
    synthesize_sapi,
)

__all__ = [
    "EdgeTTSAdapter",
    "KokoroTTSAdapter",
    "SapiTTSAdapter",
    "synthesize_local_neural",
    "synthesize_sapi",
]


class KokoroTTSAdapter:
    """Offline neural TTS adapter wrapping ``synthesize_local_neural``."""

    name: str = "kokoro"

    def __init__(
        self,
        model_path: Path | str | None = None,
        voices_path: Path | str | None = None,
        voice: str = "af_heart",
        speed: float = 1.0,
        synth_fn: Callable[..., tuple[Any, int] | None] | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.voices_path = Path(voices_path) if voices_path is not None else None
        self.voice = voice
        self.speed = speed
        self._synth_fn = synth_fn or synthesize_local_neural

    def available(self) -> bool:
        """Return True when the configured local model (and optional voices) file exists."""
        if self.model_path is None or not self.model_path.is_file():
            return False
        if self.voices_path is not None and not self.voices_path.is_file():
            return False
        return True

    def synth(self, text: str) -> Audio | None:
        """Synthesize ``text`` into a mono ``Audio`` buffer, or None on failure."""
        result = self._synth_fn(
            text,
            model_path=self.model_path,
            voices_path=self.voices_path,
            voice=self.voice,
            speed=self.speed,
        )
        if result is None:
            return None
        samples, sample_rate = result
        return Audio(samples=samples, sample_rate=int(sample_rate))


class EdgeTTSAdapter:
    """Online neural TTS adapter backed by ``edge-tts`` and ``miniaudio``."""

    name: str = "edge"

    def __init__(
        self,
        voice: str = "en-US-AriaNeural",
        rate: str = "+0%",
        net: Net | None = None,
        fetch_fn: Callable[[str], bytes] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self.voice = voice
        self.rate = rate
        self._net = net
        self._fetch_fn = fetch_fn
        self._loop = loop
        self._lock = threading.Lock()
        self._seq = 0
        self._active_future: concurrent.futures.Future[bytes] | None = None

    def available(self) -> bool:
        """Return True when network connectivity is available (or no probe is configured)."""
        return bool(self._net.online()) if self._net is not None else True

    def cancel(self) -> None:
        """Cancel any in-flight edge-tts synthesis future."""
        with self._lock:
            self._seq += 1
            fut = self._active_future
        if fut is not None:
            fut.cancel()

    def _run_fetch(self, cleaned_text: str) -> bytes:
        """Execute ``fetch_edge_audio`` safely from synchronous code."""
        if self._fetch_fn is not None:
            return self._fetch_fn(cleaned_text)
        if self._loop is not None:
            with self._lock:
                start_seq = self._seq
            fut = asyncio.run_coroutine_threadsafe(
                fetch_edge_audio(cleaned_text, self.voice, self.rate), self._loop
            )
            with self._lock:
                if self._seq != start_seq:
                    fut.cancel()
                    return b""
                self._active_future = fut
            try:
                return fut.result()
            finally:
                with self._lock:
                    if self._active_future is fut:
                        self._active_future = None
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(fetch_edge_audio(cleaned_text, self.voice, self.rate))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run, fetch_edge_audio(cleaned_text, self.voice, self.rate)
            ).result()

    def synth(self, text: str) -> Audio | None:
        """Synthesize ``text`` via edge-tts into 24kHz mono int16 ``Audio``."""
        cleaned = clean_for_speech(text)
        if not cleaned:
            return None
        try:
            mp3_bytes = self._run_fetch(cleaned)
            if not mp3_bytes:
                return None
            dec = miniaudio.decode(
                mp3_bytes,
                output_format=miniaudio.SampleFormat.SIGNED16,
                nchannels=1,
                sample_rate=24000,
            )
            samples = np.frombuffer(dec.samples, dtype=np.int16).copy()
            return Audio(samples=samples, sample_rate=int(dec.sample_rate))
        except Exception:
            return None


class SapiTTSAdapter:
    """Offline Windows SAPI TTS adapter implementing ``beyond.ports.TTS``."""

    name: str = "sapi"

    def __init__(self, synth_fn: Callable[[str], AudioData | None] | None = None) -> None:
        self._synth_fn = synth_fn or synthesize_sapi

    def available(self) -> bool:
        """Return True (SAPI is available as the offline Windows fallback)."""
        return True

    def synth(self, text: str) -> Audio | None:
        """Synthesize ``text`` via Windows SAPI into mono int16 ``Audio``."""
        result = self._synth_fn(text)
        if result is None:
            return None
        samples, sample_rate = result
        return Audio(samples=samples, sample_rate=int(sample_rate))
