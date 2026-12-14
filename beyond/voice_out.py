"""Speech synthesis and playback pipeline for Beyond."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import io
import os
import queue
import re
import subprocess
import threading
import wave
from pathlib import Path
from typing import Callable

import edge_tts
import miniaudio
import numpy as np
import sounddevice as sd

try:
    from beyond.text import clean_for_speech
except ImportError:
    _EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")

    def clean_for_speech(s: str) -> str:
        """Strip URLs, emojis, and markdown symbols before TTS."""
        s = re.sub(r"https?://\S+", "", s)
        s = _EMOJI_RE.sub("", s)
        s = re.sub(r"[*_`#>~|]", "", s)
        return re.sub(r"\s+", " ", s).strip()


AudioData = tuple[np.ndarray, int]
_VALID_TTS_ENGINES = ("auto", "local", "edge", "sapi")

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


def _default_play(audio: np.ndarray, sample_rate: int) -> None:
    sd.play(audio, sample_rate)
    sd.wait()


def _default_stop() -> None:
    try:
        sd.stop()
    except Exception:
        pass


def synthesize_sapi(text: str) -> AudioData | None:
    """Offline Windows SAPI fallback returning PCM int16 audio and sample rate.

    Uses PowerShell System.Speech writing WAV to an in-memory stream encoded as
    base64 so playback goes through sounddevice and supports uniform Esc interrupts.
    """
    cleaned = clean_for_speech(text)
    if not cleaned:
        return None

    env = os.environ.copy()
    env["BEYOND_TTS_TEXT_B64"] = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")

    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _SAPI_PS_SCRIPT],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
            print(f"[sapi tts error] {err}")
            return None

        b64_wav = (proc.stdout or "").strip()
        if not b64_wav:
            return None

        wav_bytes = base64.b64decode(b64_wav)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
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


def synthesize_local_neural(
    text: str,
    model_path: Path | None = None,
    voices_path: Path | None = None,
    voice: str = "af_heart",
    speed: float = 1.0,
) -> tuple[np.ndarray, int] | None:
    """Offline neural TTS via optional kokoro_onnx or piper, returning int16 PCM.

    Returns None gracefully if text is empty, model files are missing, or
    neither optional backend library is available.
    """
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
            if voices_p is not None:
                kokoro = kokoro_onnx.Kokoro(str(model_p), str(voices_p))
            else:
                kokoro = kokoro_onnx.Kokoro(str(model_p))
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
            if voices_p is not None:
                piper_voice = PiperVoice.load(str(model_p), config_path=str(voices_p))
            else:
                piper_voice = PiperVoice.load(str(model_p))
            raw = b"".join(piper_voice.synthesize_stream_raw(cleaned))
            sample_rate = int(getattr(getattr(piper_voice, "config", None), "sample_rate", 22050))
            audio = _to_int16_audio(raw, sample_rate)
            if audio is not None:
                return audio
        except Exception as exc:
            print(f"[local tts error] piper failed: {exc}")

    return None


class Speaker:
    """Overlapped TTS synthesis and audio playback with generation-counter interrupts."""

    def __init__(
        self,
        voice: str = "en-GB-RyanNeural",
        tts_rate: str = "+5%",
        name: str = "Beyond",
        synth_fn: Callable[[str], AudioData | None] | None = None,
        play_fn: Callable[[np.ndarray, int], None] | None = None,
        stop_fn: Callable[[], None] | None = None,
        tts_engine: str = "auto",
        local_tts_model: Path | None = None,
        local_tts_voices: Path | None = None,
    ) -> None:
        if tts_engine not in _VALID_TTS_ENGINES:
            raise ValueError(
                f"Invalid tts_engine {tts_engine!r}; expected one of {_VALID_TTS_ENGINES}"
            )
        self.voice = voice
        self.tts_rate = tts_rate
        self.name = name
        self.tts_engine = tts_engine
        self.local_tts_model = Path(local_tts_model) if local_tts_model is not None else None
        self.local_tts_voices = Path(local_tts_voices) if local_tts_voices is not None else None
        self._synth_fn = synth_fn
        self._play_fn = play_fn or _default_play
        self._stop_fn = stop_fn or _default_stop

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._gen_id = 0
        self._pending = 0
        self._closed = False
        self._active_future: concurrent.futures.Future[bytes] | None = None

        self._text_q: queue.Queue[tuple[int, str] | None] = queue.Queue()
        self._audio_q: queue.Queue[tuple[int, AudioData | None] | None] = queue.Queue()

        self._loop = asyncio.new_event_loop()
        self._loop_ready = threading.Event()
        self._loop_thread = threading.Thread(
            target=self._run_event_loop,
            name="speaker-asyncio",
            daemon=True,
        )
        self._loop_thread.start()
        self._loop_ready.wait(timeout=5.0)

        self._synth_thread = threading.Thread(
            target=self._synth_loop,
            name="speaker-synth",
            daemon=True,
        )
        self._play_thread = threading.Thread(
            target=self._play_loop,
            name="speaker-play",
            daemon=True,
        )
        self._synth_thread.start()
        self._play_thread.start()

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.call_soon(self._loop_ready.set)
        try:
            self._loop.run_forever()
        finally:
            pending_tasks = asyncio.all_tasks(self._loop)
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                self._loop.run_until_complete(
                    asyncio.gather(*pending_tasks, return_exceptions=True)
                )
            self._loop.close()

    def _is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def current_generation(self) -> int:
        """Return the active speech generation ID."""
        with self._lock:
            return self._gen_id

    def is_interrupted(self, gen_id: int) -> bool:
        """Return True if an interrupt occurred since ``gen_id`` was captured."""
        with self._lock:
            return gen_id != self._gen_id

    def say(self, text: str) -> int:
        """Queue ``text`` for synthesis and playback under the current generation."""
        print(f"{self.name}: {text}")
        with self._cond:
            if self._closed:
                return self._gen_id
            gen = self._gen_id
            self._pending += 1
            self._text_q.put((gen, text))
            return gen

    def interrupt(self) -> None:
        """Invalidate queued/playing audio and advance the generation counter."""
        with self._cond:
            self._gen_id += 1
            active_fut = self._active_future
            self._cond.notify_all()
        if active_fut is not None:
            active_fut.cancel()
        self._stop_fn()

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until all queued speech finishes or is skipped, or ``timeout`` expires."""
        with self._cond:
            if self._pending == 0:
                return True
            return self._cond.wait_for(lambda: self._pending == 0, timeout=timeout)

    def close(self) -> None:
        """Stop worker threads and the persistent asyncio event loop cleanly."""
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._gen_id += 1
            active_fut = self._active_future
            self._cond.notify_all()

        if active_fut is not None:
            active_fut.cancel()
        try:
            self._stop_fn()
        except Exception:
            pass

        self._text_q.put(None)
        current = threading.current_thread()
        if current is not self._synth_thread:
            self._synth_thread.join(timeout=2.0)

        self._audio_q.put(None)
        if current is not self._play_thread:
            self._play_thread.join(timeout=2.0)

        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if current is not self._loop_thread:
            self._loop_thread.join(timeout=2.0)

    def __enter__(self) -> Speaker:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _done(self) -> None:
        with self._cond:
            self._pending = max(0, self._pending - 1)
            if self._pending == 0:
                self._cond.notify_all()

    async def _fetch_edge_audio(self, cleaned_text: str) -> bytes:
        buf = bytearray()
        communicator = edge_tts.Communicate(cleaned_text, self.voice, rate=self.tts_rate)
        async for chunk in communicator.stream():
            if chunk.get("type") == "audio":
                buf += chunk["data"]
        return bytes(buf)

    def _synth_edge(self, cleaned: str, gen: int) -> tuple[AudioData | None, bool]:
        """Synthesize via edge-tts. Returns (audio, cancelled)."""
        try:
            fut = asyncio.run_coroutine_threadsafe(
                self._fetch_edge_audio(cleaned),
                self._loop,
            )
            with self._lock:
                if gen != self._gen_id or self._closed:
                    fut.cancel()
                    return None, True
                self._active_future = fut
            try:
                mp3_bytes = fut.result()
            finally:
                with self._lock:
                    if self._active_future is fut:
                        self._active_future = None

            if self.is_interrupted(gen) or self._is_closed():
                return None, True
            if not mp3_bytes:
                raise RuntimeError("edge-tts returned empty audio")

            dec = miniaudio.decode(
                mp3_bytes,
                output_format=miniaudio.SampleFormat.SIGNED16,
                nchannels=1,
                sample_rate=24000,
            )
            audio_data: AudioData = (
                np.frombuffer(dec.samples, dtype=np.int16).copy(),
                int(dec.sample_rate),
            )
            return audio_data, False
        except concurrent.futures.CancelledError:
            return None, True
        except Exception as exc:
            if self.is_interrupted(gen) or self._is_closed():
                return None, True
            print(f"[tts error] {exc}; falling back to SAPI")
            return None, False

    def _try_local_neural(self, cleaned: str) -> AudioData | None:
        try:
            return synthesize_local_neural(
                cleaned,
                model_path=self.local_tts_model,
                voices_path=self.local_tts_voices,
            )
        except Exception as exc:
            print(f"[local tts error] {exc}")
            return None

    def _default_synth(self, text: str, gen: int) -> AudioData | None:
        cleaned = clean_for_speech(text)
        if not cleaned:
            return None
        if self.is_interrupted(gen) or self._is_closed():
            return None

        if self.tts_engine == "sapi":
            return synthesize_sapi(cleaned)

        if self.tts_engine in ("local", "auto") and (
            self.tts_engine == "local" or self.local_tts_model is not None
        ):
            audio = self._try_local_neural(cleaned)
            if self.is_interrupted(gen) or self._is_closed():
                return None
            if audio is not None:
                return audio

        if self.tts_engine in ("edge", "auto"):
            audio, cancelled = self._synth_edge(cleaned, gen)
            if cancelled or self.is_interrupted(gen) or self._is_closed():
                return None
            if audio is not None:
                return audio

        if self.is_interrupted(gen) or self._is_closed():
            return None
        return synthesize_sapi(cleaned)

    def _synth_loop(self) -> None:
        while True:
            item = self._text_q.get()
            if item is None:
                break
            gen, text = item
            if self.is_interrupted(gen) or self._is_closed():
                self._done()
                continue

            audio: AudioData | None = None
            try:
                if self._synth_fn is not None:
                    audio = self._synth_fn(text)
                else:
                    audio = self._default_synth(text, gen)
            except Exception as exc:
                print(f"[tts error] {exc}")
                audio = None

            if self.is_interrupted(gen) or self._is_closed():
                self._done()
                continue
            self._audio_q.put((gen, audio))

    def _play_loop(self) -> None:
        while True:
            item = self._audio_q.get()
            if item is None:
                break
            gen, audio = item
            try:
                if audio is not None and not self.is_interrupted(gen) and not self._is_closed():
                    self._play_fn(*audio)
            except Exception as exc:
                print(f"[tts play error] {exc}")
            finally:
                self._done()
