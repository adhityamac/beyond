"""Shared low-level TTS synthesis helpers (Kokoro/Piper, Edge, Windows SAPI)."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import os
import subprocess
import sounddevice as sd
import threading
import wave
from pathlib import Path

import edge_tts
import miniaudio
import numpy as np

from beyond.core.text import clean_for_speech
from beyond.voice_fx import apply_voice_fx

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


def to_int16_audio(samples: object, sample_rate: int) -> AudioData | None:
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
    env = {
        **os.environ,
        "BEYOND_TTS_TEXT_B64": base64.b64encode(cleaned.encode("utf-8")).decode("ascii"),
    }
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _SAPI_PS_SCRIPT],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
        )
        if proc.returncode != 0:
            print(f"[sapi tts error] {(proc.stderr or '').strip() or f'exit code {proc.returncode}'}")
            return None
        b64_wav = (proc.stdout or "").strip()
        if not b64_wav:
            return None
        with wave.open(io.BytesIO(base64.b64decode(b64_wav)), "rb") as wf:
            nchannels, sampwidth, framerate, nframes = (
                wf.getnchannels(),
                wf.getsampwidth(),
                wf.getframerate(),
                wf.getnframes(),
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
            audio = to_int16_audio(samples, sample_rate)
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
            audio = to_int16_audio(raw, sample_rate)
            if audio is not None:
                return audio
        except Exception as exc:
            print(f"[local tts error] piper failed: {exc}")
    return None


async def fetch_edge_audio(cleaned_text: str, voice: str, rate: str) -> bytes:
    """Stream MP3 audio bytes from ``edge_tts.Communicate``."""
    buf = bytearray()
    communicator = edge_tts.Communicate(cleaned_text, voice, rate=rate)
    async for chunk in communicator.stream():
        if chunk.get("type") == "audio":
            buf += chunk["data"]
    return bytes(buf)


def decode_edge_mp3(mp3_bytes: bytes) -> AudioData:
    """Decode edge-tts MP3 bytes into 24kHz mono int16 PCM."""
    dec = miniaudio.decode(
        mp3_bytes,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=24000,
    )
    return np.frombuffer(dec.samples, dtype=np.int16).copy(), int(dec.sample_rate)


def run_speaker_event_loop(loop: asyncio.AbstractEventLoop, ready: threading.Event) -> None:
    """Run a background asyncio loop until stopped, cancelling pending tasks on exit."""
    asyncio.set_event_loop(loop)
    loop.call_soon(ready.set)
    try:
        loop.run_forever()
    finally:
        pending_tasks = asyncio.all_tasks(loop)
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            loop.run_until_complete(asyncio.gather(*pending_tasks, return_exceptions=True))
        loop.close()


def synth_edge_sync(
    cleaned: str,
    voice: str,
    rate: str,
    loop: asyncio.AbstractEventLoop,
    is_stale,
    register_future,
) -> tuple[AudioData | None, bool]:
    """Run ``fetch_edge_audio`` on ``loop`` with cancellable future tracking."""
    try:
        fut = asyncio.run_coroutine_threadsafe(fetch_edge_audio(cleaned, voice, rate), loop)
        if not register_future(fut):
            fut.cancel()
            return None, True
        try:
            mp3_bytes = fut.result()
        finally:
            register_future(None, expected=fut)
        if is_stale():
            return None, True
        if not mp3_bytes:
            raise RuntimeError("edge-tts returned empty audio")
        return decode_edge_mp3(mp3_bytes), False
    except concurrent.futures.CancelledError:
        return None, True
    except Exception as exc:
        if is_stale():
            return None, True
        print(f"[tts error] {exc}; falling back to SAPI")
        return None, False


def default_play(audio: np.ndarray, sample_rate: int) -> None:
    """Play PCM audio via sounddevice and block until finished."""
    sd.play(audio, sample_rate)
    sd.wait()


def default_stop() -> None:
    """Stop active sounddevice playback."""
    try:
        sd.stop()
    except Exception:
        pass


def synth_default_tts(
    cleaned: str,
    *,
    tts_engine: str,
    local_tts_model: Path | None,
    local_tts_voices: Path | None,
    synth_local_fn,
    synth_edge_fn,
    synth_sapi_fn,
    is_stale,
) -> AudioData | None:
    """Run default ADR-003 TTS fallback chain: local -> edge -> sapi."""
    audio: AudioData | None = None
    if tts_engine == "sapi":
        audio = synth_sapi_fn(cleaned)
    elif tts_engine in ("local", "auto") and (tts_engine == "local" or local_tts_model is not None):
        try:
            audio = synth_local_fn(
                cleaned, model_path=local_tts_model, voices_path=local_tts_voices
            )
        except Exception as exc:
            print(f"[local tts error] {exc}")
            audio = None
        if is_stale():
            return None
    if audio is None and tts_engine in ("edge", "auto"):
        audio, cancelled = synth_edge_fn(cleaned)
        if cancelled or is_stale():
            return None
    if audio is None:
        audio = None if is_stale() else synth_sapi_fn(cleaned)
    if audio is None:
        return None
    samples, sr = audio
    return apply_voice_fx(samples, sr), sr
