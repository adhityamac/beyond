"""TTS adapters (Kokoro local neural, Edge online, Windows SAPI) implementing ``beyond.ports.TTS``."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import os
import subprocess
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import edge_tts
import miniaudio
import numpy as np

from beyond.core.text import clean_for_speech
from beyond.core.types import Audio
from beyond.ports import Net

AudioData = tuple[np.ndarray, int]

_SAPI_PS_SCRIPT = """
Add-Type -AssemblyName System.Speech
$text = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($env:BEYOND_TTS_TEXT_B64))
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$ms = New-Object System.IO.MemoryStream
try {
    $synth.SetOutputToWaveStream($ms)
    $synth.Speak($text)
    [Convert]::ToBase64String($ms.ToArray())
} finally {
    $synth.Dispose()
    $ms.Dispose()
}
""".strip()


def _to_int16_audio(samples: object, sample_rate: int) -> AudioData | None:
    """Normalize float32/int16/bytes audio samples to mono int16 ndarray."""
    if isinstance(samples, (bytes, bytearray)):
        arr = np.frombuffer(samples, dtype=np.int16).copy()
    else:
        arr = np.asarray(samples)
    if arr.size == 0:
        return None
    if arr.ndim > 1:
        arr = np.squeeze(arr)
        if arr.ndim > 1:
            arr = arr[:, 0]
    if np.issubdtype(arr.dtype, np.floating):
        arr = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    elif arr.dtype != np.int16:
        arr = arr.astype(np.int16)
    else:
        arr = arr.copy()
    return arr, int(sample_rate)


def synthesize_sapi(text: str) -> AudioData | None:
    """Offline Windows SAPI fallback returning PCM int16 audio and sample rate."""
    cleaned = clean_for_speech(text)
    if not cleaned:
        return None
    env = {**os.environ, "BEYOND_TTS_TEXT_B64": base64.b64encode(cleaned.encode("utf-8")).decode("ascii")}
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _SAPI_PS_SCRIPT],
            capture_output=True, text=True, timeout=15, env=env,
        )
        if proc.returncode != 0:
            print(f"[sapi tts error] {(proc.stderr or '').strip() or f'exit code {proc.returncode}'}")
            return None
        b64_wav = (proc.stdout or "").strip()
        if not b64_wav:
            return None
        with wave.open(io.BytesIO(base64.b64decode(b64_wav)), "rb") as wf:
            nchannels, sampwidth, framerate, nframes = (
                wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
            )
            raw = wf.readframes(nframes)
        if not raw or nframes == 0:
            return None
        if sampwidth == 2:
            samples = np.frombuffer(raw, dtype=np.int16)
        elif sampwidth == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128) << 8
        elif sampwidth == 4:
            samples = (np.frombuffer(raw, dtype=np.int32) >> 16).astype(np.int16)
        else:
            print(f"[sapi tts error] unsupported WAV sample width: {sampwidth}")
            return None
        if nchannels > 1:
            samples = samples.reshape(-1, nchannels)[:, 0]
        return samples.copy(), int(framerate)
    except Exception as exc:
        print(f"[sapi tts error] {exc}")
        return None


def synthesize_local_neural(
    text: str,
    model_path: Path | None = None,
    voices_path: Path | None = None,
    voice: str = "af_heart",
    speed: float = 1.0,
) -> AudioData | None:
    """Offline neural TTS via optional kokoro_onnx or piper, returning int16 PCM."""
    cleaned = clean_for_speech(text)
    if not cleaned or model_path is None:
        return None
    model_p = Path(model_path)
    if not model_p.is_file():
        return None
    voices_p = Path(voices_path) if voices_path is not None else None
    if voices_p is not None and not voices_p.is_file():
        return None

    try:
        import kokoro_onnx  # type: ignore[import-not-found]
    except ImportError:
        kokoro_onnx = None
    if kokoro_onnx is not None:
        try:
            kokoro = (
                kokoro_onnx.Kokoro(str(model_p), str(voices_p))
                if voices_p is not None
                else kokoro_onnx.Kokoro(str(model_p))
            )
            samples, sample_rate = kokoro.create(cleaned, voice=voice, speed=speed)
            audio = _to_int16_audio(samples, sample_rate)
            if audio is not None:
                return audio
        except Exception as exc:
            print(f"[local tts error] kokoro_onnx failed: {exc}")

    try:
        from piper.voice import PiperVoice  # type: ignore[import-not-found]
    except ImportError:
        PiperVoice = None
    if PiperVoice is not None:
        try:
            piper_voice = (
                PiperVoice.load(str(model_p), config_path=str(voices_p))
                if voices_p is not None
                else PiperVoice.load(str(model_p))
            )
            raw = b"".join(piper_voice.synthesize_stream_raw(cleaned))
            sample_rate = int(getattr(getattr(piper_voice, "config", None), "sample_rate", 22050))
            audio = _to_int16_audio(raw, sample_rate)
            if audio is not None:
                return audio
        except Exception as exc:
            print(f"[local tts error] piper failed: {exc}")
    return None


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
            text, model_path=self.model_path, voices_path=self.voices_path,
            voice=self.voice, speed=self.speed,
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
        self._active_future: concurrent.futures.Future[bytes] | None = None

    def available(self) -> bool:
        """Return True when network connectivity is available (or no probe is configured)."""
        return bool(self._net.online()) if self._net is not None else True

    def cancel(self) -> None:
        """Cancel any in-flight edge-tts synthesis future."""
        fut = self._active_future
        if fut is not None:
            fut.cancel()

    async def _fetch_edge_audio(self, cleaned_text: str) -> bytes:
        """Stream MP3 audio bytes from ``edge_tts.Communicate``."""
        buf = bytearray()
        communicator = edge_tts.Communicate(cleaned_text, self.voice, rate=self.rate)
        async for chunk in communicator.stream():
            if chunk.get("type") == "audio":
                buf += chunk["data"]
        return bytes(buf)

    def _run_fetch(self, cleaned_text: str) -> bytes:
        """Execute ``_fetch_edge_audio`` safely from synchronous code."""
        if self._fetch_fn is not None:
            return self._fetch_fn(cleaned_text)
        if self._loop is not None:
            fut = asyncio.run_coroutine_threadsafe(self._fetch_edge_audio(cleaned_text), self._loop)
            self._active_future = fut
            try:
                return fut.result()
            finally:
                if self._active_future is fut:
                    self._active_future = None
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._fetch_edge_audio(cleaned_text))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self._fetch_edge_audio(cleaned_text)).result()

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
                mp3_bytes, output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1, sample_rate=24000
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
